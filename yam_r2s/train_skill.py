"""Train a three-camera packing student by imitation and dataset aggregation."""

import argparse
import json
from pathlib import Path

from .rollouts import workers


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--evaluate", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--demos", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--rollouts", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--fine-epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=200, help="Final test episodes")
    parser.add_argument("--test-set", type=int, default=0)
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    if bool(a.run) != bool(a.teacher):
        parser.error("Use --teacher only with a fresh --run")
    if bool(a.report) != bool(a.evaluate):
        parser.error("Use --report with --evaluate")
    if not 0 <= a.test_set < 2**40 or (a.test_set and not a.evaluate):
        parser.error("Use --test-set only for evaluation, in [0, 2**40)")
    if (
        min(
            a.demos,
            a.workers,
            a.epochs,
            a.fine_epochs,
            a.batch,
            a.validation,
            a.episodes,
            a.rollouts,
        )
        < 1
        or a.rounds < 0
    ):
        parser.error("Expected positive counts and nonnegative rounds")
    return a


def seeds(split, index, start, count):
    return [(7 << 110) + (split << 90) + (index << 42) + i for i in range(start, start + count)]


def load(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def save(path, data):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def gather(run, cfg, index, count, exchange, teacher, student, device):
    """Persist bounded chunks so an interrupted collection can reuse completed work."""
    from .skill_policy import batch, rollout, summary

    n = cfg["rollouts"] if index else cfg["demos"]
    attempts = accepted = part = 0
    while accepted < n:
        path = run / f"data-{index:02d}-{part:05d}.pt"
        part += 1
        if path.exists():
            meta = load(path)
            accepted, attempts = meta["accepted"], meta["attempts"]
            del meta
            continue
        rows, trials = [], []
        goal = min(n, accepted + 64)
        while accepted < goal:
            size = min(count, goal - accepted, n * 4 - attempts)
            if not size:
                raise RuntimeError(f"Teacher succeeded only {accepted}/{attempts} times")
            labels, results = rollout(
                exchange,
                cfg["layout"],
                seeds(0, index, attempts, size),
                device,
                policy=student if index else None,
                teacher=teacher,
            )
            trials.extend(results)
            attempts += size
            for sample, result in zip(labels, results, strict=True):
                if index or result["success"]:
                    # Emphasize teacher corrections on failed student trajectories.
                    weight = 2 if index and not result["success"] else 1
                    rows.extend((*row, weight) for row in sample)
                    accepted += 1
        save(path, dict(data=batch(rows, "cpu"), accepted=accepted, attempts=attempts))
        print(
            f"Round {index} collected {accepted}/{n} ({attempts} attempts)",
            summary(trials),
            flush=True,
        )


def dataset(run, index):
    import torch
    from torch.utils.data import ConcatDataset, TensorDataset

    # The saved chunks are CPU tensors. Map their storage without duplicating RGB
    # across host RAM and VRAM. ConcatDataset only concatenates sample indices.
    shards = []
    for r in range(index + 1):
        for path in sorted(run.glob(f"data-{r:02d}-*.pt")):
            shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            shards.append(TensorDataset(*shard["data"]))
    return ConcatDataset(shards)


def main():
    a = arguments()
    import torch

    from .ppo import Teacher
    from .skill_policy import SkillPolicy, fit, rollout, summary

    torch.set_num_threads(1)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and the PyTorch installation.")
    print("Device", torch.cuda.get_device_name() if a.device == "cuda" else "CPU", flush=True)
    run = a.run or a.resume
    spec = "cleo.skill/v1"
    if a.run:
        expert = load(a.teacher)
        if expert["spec"] != "cleo.ppo/v1":
            raise ValueError("Expected a PPO teacher")
        cfg = {
            name: getattr(a, name)
            for name in (
                "demos",
                "rounds",
                "rollouts",
                "epochs",
                "fine_epochs",
                "batch",
                "validation",
                "episodes",
            )
        }
        cfg.update(
            layout=expert["config"]["layout"],
            teacher=str(a.teacher),
            teacher_update=expert["update"],
            conditioned=expert["config"].get("domain") == "mixed",
            domain="fixed",
        )
        run.mkdir(parents=True, exist_ok=False)
        save(run / "teacher.pt", expert["model"])
        write(run / "config.json", cfg)
    elif a.resume:
        cfg = json.loads((run / "config.json").read_text())
    else:
        if a.report.exists():
            raise FileExistsError(a.report)
        cfg = load(a.evaluate)["config"]
    torch.manual_seed(42)
    policy = SkillPolicy().to(a.device)

    def restore(path):
        ckpt = load(path)
        if ckpt["spec"] != spec or ckpt["config"] != cfg:
            raise ValueError("Incompatible student checkpoint")
        policy.load_state_dict(ckpt["model"])
        policy.eval()
        return ckpt

    def evaluate(exchange, split, block, n, index, path):
        trials = []
        policy.eval()
        for i in range(0, n, a.workers):
            group = seeds(split, block, i, min(a.workers, n - i))
            _, rows = rollout(exchange, cfg["layout"], group, a.device, policy=policy)
            trials.extend(rows)
        metrics = summary(trials)
        report = dict(
            round=index,
            split="test" if split == 2 else "validation",
            block=block,
            summary=metrics,
            trials=trials,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, report)
        print(report["split"], index, json.dumps(metrics), flush=True)
        return metrics

    with workers(cfg["layout"], a.workers, conditioned=cfg["conditioned"]) as exchange:
        if a.evaluate:
            index = restore(a.evaluate)["round"]
            evaluate(exchange, 2, a.test_set, a.episodes, index, a.report)
            return
        teacher = Teacher(cfg["conditioned"]).to(a.device)
        teacher.load_state_dict(load(run / "teacher.pt"))
        teacher.eval()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0005)
        start, best = 0, None
        if (run / "latest.pt").is_file():
            checkpoint = restore(run / "latest.pt")
            optimizer.load_state_dict(checkpoint["optimizer"])
            start, best = checkpoint["round"] + 1, checkpoint["best"]
        for index in range(start, cfg["rounds"] + 1):
            torch.manual_seed(42 + index)
            gather(run, cfg, index, a.workers, exchange, teacher, policy, a.device)
            for group in optimizer.param_groups:
                group["lr"] = 0.00015 if index else 0.0005
            data = dataset(run, index)
            print(
                f"Round {index} fitting {len(data)} saved decisions, "
                f"batch {cfg['batch']} on {a.device}",
                flush=True,
            )
            fit(
                policy,
                optimizer,
                data,
                cfg["fine_epochs"] if index else cfg["epochs"],
                cfg["batch"],
                index == 0,
            )
            del data
            metrics = evaluate(
                exchange, 1, 0, cfg["validation"], index, run / f"validation-{index:02d}.json"
            )
            score = (metrics["success_rate"], metrics["mean_return"])
            snapshot = dict(spec=spec, config=cfg, model=policy.state_dict(), round=index)
            if best is None or score > best:
                best = score
                save(run / "best.pt", snapshot)
            save(run / "latest.pt", dict(**snapshot, best=best, optimizer=optimizer.state_dict()))
        index = restore(run / "best.pt")["round"]
        if not (run / "test.json").exists():
            evaluate(exchange, 2, 0, cfg["episodes"], index, run / "test.json")
        print(f"Best validation round {index}. Results in {run}/test.json")


if __name__ == "__main__":
    main()
