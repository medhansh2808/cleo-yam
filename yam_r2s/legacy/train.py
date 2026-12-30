"""Simulation-only PPO teacher training and deterministic evaluation."""

import argparse
import json
import time
from pathlib import Path

from yam_r2s.simulation.domains import DOMAINS, EXTRA
from yam_r2s.training.rollouts import workers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="Create a fresh run directory")
    mode.add_argument("--resume", type=Path, help="Continue a run directory from latest.pt")
    mode.add_argument("--evaluate", type=Path, help="Evaluate a checkpoint on reserved test seeds")
    p.add_argument(
        "--layout", type=Path, default=Path(__file__).resolve().parents[2] / "examples/bottles.json"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--updates", type=int, help="Total PPO updates, including completed ones")
    p.add_argument("--batch", type=int, default=64, help="Complete training episodes per update")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jitter-mm", type=float, default=12.0)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-episodes", type=int, default=12, help="Fixed validation layouts")
    p.add_argument("--episodes", type=int, default=100, help="Reserved test episodes")
    p.add_argument("--report", type=Path, help="New test JSON file")
    p.add_argument(
        "--domain", choices=DOMAINS, help="mixed trains replacements, wide and novel are test only"
    )
    p.add_argument("--init-from", type=Path, help="Initialize a new mixed run from a fixed teacher")
    p.add_argument("--test-set", type=int, default=0, help="Independent evaluation seed block")
    a = p.parse_args()
    if not 0 <= a.test_set < 2**40 or (a.test_set and not a.evaluate):
        p.error("Use --test-set only with --evaluate and a nonnegative 40-bit integer")
    if a.init_from and not (a.run and a.domain == "mixed"):
        p.error("--init-from needs --run and --domain mixed")
    if a.domain and (a.resume or (a.run and a.domain in ("wide", "novel"))):
        p.error("Resume uses the saved domain. Wide and novel are evaluation only.")
    if (
        min(a.workers, a.batch, a.eval_every, a.eval_episodes, a.episodes) < 1
        or a.seed < 0
        or (a.updates is not None and a.updates <= 0)
        or not 0 <= a.jitter_mm <= 20
    ):
        p.error("Use positive counts, nonnegative seed and 0 to 20 mm jitter")
    if a.report and not a.evaluate:
        p.error("--report requires --evaluate")
    return a


def seeds(seed, split, index, n):
    # Disjoint integer ranges for training, validation and final test.
    return [(seed << 96) + (split << 80) + (index << 40) + i for i in range(n)]


def main():
    # Spawned MuJoCo processes never import the training stack or open a CUDA context.
    args = parse_args()
    import torch

    from yam_r2s.training.ppo import Teacher, collect, optimize, summarize

    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and bash setup_rl.sh cu128")
    print(
        "Torch",
        torch.__version__,
        "device",
        torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
        flush=True,
    )
    run = args.resume or args.run
    checkpoint = None
    if args.resume or args.evaluate:
        path = args.evaluate or run / "latest.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["spec"] != "cleo.ppo/v1":
            raise ValueError("Unsupported checkpoint")
        config = checkpoint["config"]
    else:
        config = dict(
            seed=args.seed,
            domain=args.domain or "fixed",
            batch=args.batch,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            jitter=args.jitter_mm / 1000,
            layout=json.loads(args.layout.read_text()),
            updates=args.updates or 100,
        )
    seed = config["seed"]
    torch.manual_seed(seed)
    conditioned = config.get("domain", "fixed") == "mixed"
    domain = args.domain or config.get("domain", "fixed")
    model = Teacher(conditioned).to(args.device)
    if args.init_from:
        parent = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if parent["spec"] != "cleo.ppo/v1" or parent["config"].get("domain", "fixed") != "fixed":
            raise ValueError("Expected a fixed-domain PPO checkpoint")
        params = parent["model"]
        for key in ("actor.0.weight", "critic.0.weight"):
            params[key] = torch.nn.functional.pad(params[key], (0, EXTRA))
        model.load_state_dict(params)
        config["initialized_from"] = str(args.init_from)
    print("Environment", domain, "shape features", conditioned, flush=True)
    optimizer = torch.optim.Adam(
        [
            {"params": model.actor.parameters(), "lr": 0.0015},
            {"params": model.critic.parameters(), "lr": 0.003},
            {"params": [model.log_std], "lr": 0.008},
        ],
        eps=1e-5,
    )
    best = None
    completed = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        completed = checkpoint["update"]
        best = checkpoint["best"]
        if args.resume:
            optimizer.load_state_dict(checkpoint["optimizer"])
    total = args.updates or config["updates"]
    if args.resume and total <= completed:
        raise SystemExit(f"Already at update {completed}. Increase --updates to continue.")
    if args.run:
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def save(name, index):
        payload = dict(
            spec="cleo.ppo/v1",
            config={**config, "updates": total},
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            update=index,
            best=best,
        )
        temp = run / (name + ".tmp")
        torch.save(payload, temp)
        temp.replace(run / (name + ".pt"))

    def log(index, split, summary):
        row = dict(update=index, split=split, **summary)
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (run / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")

    def validate(exchange, index):
        nonlocal best
        _, episodes = collect(
            model,
            exchange,
            args.workers,
            seeds(seed, 1, 0, config["eval_episodes"]),
            config["jitter"],
            deterministic=True,
        )
        summary = summarize(episodes)
        log(index, "validation", summary)
        score = (summary["success_rate"], summary["mean_return"])
        if best is None or score > best:
            best = score
            save("best", index)
            (run / "best_episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")

    with workers(config["layout"], args.workers, domain, conditioned) as exchange:
        if args.evaluate:
            _, episodes = collect(
                model,
                exchange,
                args.workers,
                seeds(seed, 2, args.test_set, args.episodes),
                config["jitter"],
                deterministic=True,
            )
            summary = summarize(episodes)
            print(json.dumps(summary, indent=2))
            if args.report:
                with args.report.open("x") as f:
                    json.dump(
                        dict(
                            update=completed,
                            domain=domain,
                            test_set=args.test_set,
                            summary=summary,
                            trials=episodes,
                        ),
                        f,
                        indent=2,
                    )
            return
        if args.run:
            validate(exchange, 0)
            save("latest", 0)
        for index in range(completed + 1, total + 1):
            start = time.monotonic()
            torch.manual_seed(seed + index)
            batch, episodes = collect(
                model,
                exchange,
                args.workers,
                seeds(seed, 0, index, config["batch"]),
                config["jitter"],
            )
            losses = optimize(model, optimizer, batch)
            summary = summarize(episodes)
            log(
                index,
                "train",
                dict(
                    **summary,
                    **losses,
                    steps_per_second=summary["control_steps"] / (time.monotonic() - start),
                ),
            )
            if index % config["eval_every"] == 0 or index == total:
                validate(exchange, index)
            save("latest", index)


if __name__ == "__main__":
    main()
