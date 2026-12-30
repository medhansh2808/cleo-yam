"""Train, resume and benchmark the adaptive simulation teacher and vision student."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from yam_r2s.simulation.adaptive_env import ACTIONS, DOMAINS, LAB, STAGES
from yam_r2s.simulation.adaptive_views import worker
from yam_r2s.training.checkpoints import load, save, write
from yam_r2s.training.rollouts import workers

SPECS = {"teacher": "cleo.adaptive-teacher/v1", "student": "cleo.adaptive-student/v1"}
LEVELS = (
    ("single", "fixed"),
    ("fixed", "mixed", "mixed"),
    ("mixed", "spread", "clutter"),
    ("mixed", "spread", "clutter", "recovery"),
)
BENCHMARKS = (
    "fixed",
    "mixed",
    "spread",
    "clutter",
    "novel",
    "wide",
    "dynamics",
    "joints",
    "camera",
    "recovery",
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("teacher", "student", "evaluate"))
    p.add_argument(
        "--pack04",
        action="store_true",
        help="Fixed identities, high side grasps, bottle XY jitter only",
    )
    p.add_argument("--pack05", action="store_true")
    p.add_argument("--run", type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, default=240, help="Teacher PPO updates")
    p.add_argument("--bc", type=int, default=80)
    p.add_argument("--dagger", type=int, default=40)
    p.add_argument("--rl", type=int, default=30, help="Student RL updates after imitation")
    p.add_argument("--batch", type=int, help="Episodes per update")
    p.add_argument("--epochs", type=int)
    p.add_argument("--minibatch", type=int, help="PPO decisions or vision windows")
    p.add_argument("--replay", type=int, default=192, help="Max imitation windows in host RAM")
    p.add_argument("--validation", type=int)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--episodes", type=int, default=64, help="Final test episodes per domain")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--domains", nargs="+", choices=DOMAINS)
    p.add_argument(
        "--variants",
        nargs="+",
        choices=("policy", "zero", "mean", "shuffle-wrists", "shuffle-top"),
        default=["policy"],
    )
    p.add_argument("--test-set", type=int, default=1)
    a = p.parse_args()
    if a.pack05:
        if a.role != "student":
            p.error("Pack05 uses the frozen Pack04 teacher")
        a.pack04 = True
    vision = a.role == "student"
    for key, default in (
        ("batch", 8 if vision else 32),
        ("minibatch", 8 if vision else 256),
        ("epochs", 3 if vision else 5),
        ("validation", 12 if vision else 36),
    ):
        if getattr(a, key) is None:
            setattr(a, key, default)
    if a.role == "evaluate":
        if not a.checkpoint or not a.report:
            p.error("evaluation needs --checkpoint and --report")
        if a.report.exists():
            p.error("choose a new report path")
        if "single" in (a.domains or ()):
            p.error("single-arm warm-up is not a benchmark")
        if any(v.startswith("shuffle") for v in a.variants) and min(a.workers, a.episodes) < 2:
            p.error("camera shuffling requires at least two workers and two episodes")
    elif not a.run:
        p.error("training needs --run")
    if (
        min(
            a.workers,
            a.batch,
            a.epochs,
            a.minibatch,
            a.validation,
            a.eval_every,
            a.updates,
            a.episodes,
            a.bc,
        )
        < 1
        or min(a.dagger, a.rl, a.replay) < 0
    ):
        p.error("invalid counts")
    if not 0 <= a.seed < 2**32 or not 0 <= a.test_set < 2**32:
        p.error("seed and test-set must be unsigned 32-bit integers")
    return a


def seed_for(seed, split, block, j):
    # Teacher, student, validation and benchmark layouts never share a random stream.
    return (seed << 104) + (split << 96) + (block << 48) + j


def training_cases(cfg, index, level, hard):
    vision = cfg["role"] == "student"
    rng = np.random.default_rng([cfg["seed"], index, 19])
    cases = []
    for j in range(cfg["batch"]):
        seed = seed_for(cfg["seed"], int(vision), index, j)
        if cfg.get("pack04"):
            if hard and rng.random() < 0.25:
                cases.append(hard[rng.integers(len(hard))])
            else:
                cases.append((seed, ("lab_easy", "lab", "lab", "lab")[level]))
            continue
        # Matched target poses force different decisions when clutter moves.
        if level >= 2 and j % 8 in (0, 1) and cfg["batch"] >= 4:
            cases.append((seed - (j % 8), "mixed" if j % 8 == 0 else "clutter"))
        elif hard and rng.random() < 0.25:
            cases.append(hard[rng.integers(len(hard))])
        else:
            prob = [0.32, 0.25, 0.23, 0.20] if level == 3 else None
            domain = str(rng.choice(LEVELS[level], p=prob))
            if level and rng.random() < 0.10:
                domain = "mixed" if vision else "fixed"
            cases.append((seed, domain))
    return cases


def evaluation_cases(cfg, count, block=None, domain=None):
    split = 2 if block is None else 3
    return [
        (
            seed_for(cfg["seed"], split, block or 0, j),
            domain or ("lab" if cfg.get("pack04") else ("mixed", "spread", "clutter")[j % 3]),
        )
        for j in range(count)
    ]


def mode_at(cfg, index):
    if cfg["role"] == "teacher":
        return "rl"
    if index <= cfg["bc"]:
        return "bc"
    return "dagger" if index <= cfg["bc"] + cfg["dagger"] else "rl"


def configuration(a):
    keys = (
        "pack04",
        "pack05",
        "seed",
        "role",
        "updates",
        "bc",
        "dagger",
        "rl",
        "validation",
        "eval_every",
        "epochs",
        "batch",
        "episodes",
        "minibatch",
        "replay",
    )
    cfg = {key: getattr(a, key) for key in keys}
    if a.role == "student":
        path = a.teacher or Path("runs/pack03/best.pt")
        expert = load(path)
        if expert["spec"] != SPECS["teacher"] or expert["config"].get("pack04", False) != a.pack04:
            raise ValueError("Expected an adaptive teacher checkpoint")
        cfg.update(
            layout=expert["config"]["layout"],
            teacher=str(path.resolve()),
            teacher_update=expert["update"],
        )
        if a.pack05:
            from yam_r2s.simulation.pack05_views import station_layout

            cfg["layout"] = station_layout(cfg["layout"])
        save(a.run / "teacher.pt", expert)
    else:
        cfg["layout"] = json.loads(
            (Path(__file__).resolve().parents[1] / "examples/bottles.json").read_text()
        )
    write(a.run / "config.json", cfg)
    return cfg


def make_model(cfg, device):
    if cfg.get("pack05"):
        from yam_r2s.training.pack05 import VisualStudent

        return VisualStudent(cfg["layout"]).to(device)
    from yam_r2s.training.adaptive_policy import Student, Teacher

    return (Student if cfg["role"] == "student" else Teacher)().to(device)


def spec_for(cfg):
    return "cleo.pack05-student/v1" if cfg.get("pack05") else SPECS[cfg["role"]]


def restore(path, device):
    ckpt = load(path)
    role = ckpt["config"].get("role")
    if role not in SPECS or ckpt["spec"] != spec_for(ckpt["config"]):
        raise ValueError("Expected an adaptive policy checkpoint")
    model = make_model(ckpt["config"], device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def paired_outcomes(policy, variant):
    """Workers finish in different orders, so always match results by scene seed."""
    wins = {row["seed"]: row["success"] for row in policy}
    other = {row["seed"]: row["success"] for row in variant}
    if wins.keys() != other.keys() or len(wins) != len(policy) or len(other) != len(variant):
        raise ValueError("Paired comparisons require matching unique seeds")
    return dict(
        policy_only=sum(wins[k] and not other[k] for k in wins),
        variant_only=sum(other[k] and not wins[k] for k in wins),
        same_outcome=sum(wins[k] == other[k] for k in wins),
    )


def evaluate(a, device):
    from yam_r2s.training.adaptive_rollout import collect, summarize

    model, ckpt = restore(a.checkpoint, device)
    cfg = ckpt["config"]
    focused = cfg.get("pack04", False)
    if a.domains is None:
        a.domains = ("lab", "lab_wide") if focused else BENCHMARKS
    if any((d in LAB) != focused for d in a.domains):
        raise ValueError("Choose domains matching the checkpoint controller")
    if cfg["role"] == "teacher" and any(v.startswith("shuffle") for v in a.variants):
        raise ValueError("Camera shuffling is for vision policies only")
    report = dict(
        checkpoint=str(a.checkpoint), update=ckpt["update"], test_set=a.test_set, results={}
    )
    with workers(cfg["layout"], a.workers, worker=worker) as exchange:
        means = None
        if "mean" in a.variants:
            _, val = collect(model, exchange, evaluation_cases(cfg, cfg["validation"]), a.workers)
            means = np.zeros((2 * len(STAGES), ACTIONS))
            actions = np.array([r for episode in val for r in episode["actions"]])
            for phase in range(len(means)):
                subset = actions[actions[:, 0] == phase, 1:]
                if len(subset):
                    means[phase] = subset.mean(axis=0)
            report["validation_mean_actions"] = means.tolist()
        for domain in a.domains:
            cases = evaluation_cases(cfg, a.episodes, a.test_set, domain)
            for variant in a.variants:
                _, trials = collect(
                    model, exchange, cases, a.workers, variant=variant, mean_actions=means
                )
                summary = summarize(trials)
                print(domain, variant, summary, flush=True)
                report["results"][domain + "/" + variant] = dict(summary=summary, trials=trials)
            if "policy" in a.variants:
                baseline = report["results"][domain + "/policy"]["trials"]
                for variant in a.variants:
                    if variant != "policy":
                        result = report["results"][domain + "/" + variant]
                        result["paired"] = paired_outcomes(baseline, result["trials"])
                        print(domain, variant, "compared with policy", result["paired"], flush=True)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    write(a.report, report)


def train(a, device):
    import torch

    from yam_r2s.training.adaptive_policy import chunks, optimize
    from yam_r2s.training.adaptive_rollout import collect, summarize

    run = a.run
    cfg = (
        json.loads((run / "config.json").read_text())
        if (run / "config.json").exists()
        else configuration(a)
    )
    if cfg.get("pack04", False) != a.pack04 or cfg.get("pack05", False) != a.pack05:
        raise ValueError("Use a separate run directory for Pack04")
    if cfg["role"] != a.role:
        raise ValueError("Run belongs to another training stage")
    if a.pack05:
        from yam_r2s.simulation.pack05_views import station_layout

        if cfg["layout"] != station_layout(cfg["layout"]):
            raise ValueError("Station changed. Use a fresh RUN_DIR.")
    vision = cfg["role"] == "student"
    total = cfg["bc"] + cfg["dagger"] + cfg["rl"] if vision else cfg["updates"]
    torch.manual_seed(cfg["seed"])
    model = make_model(cfg, device)
    if a.pack05 and not (run / "latest.pt").exists():
        source = load(run / "perception.pt")
        if source["layout"] != cfg["layout"]:
            raise ValueError("Wrong perception layout")
        model.detector.load_state_dict(source["model"])
    teacher = restore(run / "teacher.pt", device)[0] if vision else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    start, best, level, hard, history = 1, None, 3 if vision else 0, [], []
    if (run / "latest.pt").exists():
        last = load(run / "latest.pt")
        if last["spec"] != spec_for(cfg) or last["config"] != cfg:
            raise ValueError("Checkpoint and configuration disagree")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        start, best, level, hard = last["update"] + 1, last["best"], last["level"], last["hard"]
        history = last.get("history", [])
        del last
        print(f"Resuming {run} at update {start} with saved configuration", flush=True)
    if start > total and (run / "test.json").exists():
        print("Already completed", run, "best validation", best, flush=True)
        return
    replay = []
    demonstrations = []
    with workers(cfg["layout"], a.workers, worker=worker) as exchange:
        if a.pack05 and start == 1:
            _, trials = collect(teacher, exchange, evaluation_cases(cfg, 12, 77, "lab"), a.workers)
            print("Frozen teacher on two-bottle scenes", summarize(trials), flush=True)
            if sum(t["success"] for t in trials) < 10:
                raise RuntimeError("Inspect teacher failures before distillation")
        for index in range(start, total + 1):
            mode = mode_at(cfg, index)
            if not vision:
                # Performance can advance the curriculum early. Reserve half the
                # budget for the full mixture even when early exploration is hard.
                minimum = min(3, int(6 * (index - 1) / total))
                if minimum > level:
                    history.clear()
                    level = minimum
            torch.manual_seed(cfg["seed"] + index)
            if vision and mode == "rl":
                model.freeze_localization()
                replay.clear()
                demonstrations.clear()
            for group in optimizer.param_groups:
                group["lr"] = (
                    0.0003 if not vision else {"bc": 0.0005, "dagger": 0.00018, "rl": 0.00003}[mode]
                )
            cases = training_cases(cfg, index, level, hard)
            print(
                f"{a.role} update {index}/{total} {mode}, collecting {len(cases)} episodes",
                flush=True,
            )
            episodes, results = collect(model, exchange, cases, a.workers, mode, teacher)
            for result in results:
                if not result["success"] and result["domain"] not in ("single", "fixed"):
                    hard.append((result["seed"], result["domain"]))
            hard = hard[-512:]
            metrics = summarize(results)
            samples = chunks(episodes, vision)
            del episodes
            training = samples
            if mode == "dagger" and not demonstrations and replay:
                # Keep half of the bounded pool for the teacher distribution.
                demonstrations, replay = replay[: len(replay) // 2], replay[len(replay) // 2 :]
            if mode != "rl":
                training = samples + replay + demonstrations
            losses = optimize(
                model,
                optimizer,
                training,
                mode,
                cfg["epochs"],
                cfg["minibatch"],
                max(0.1, 1.0 - (index - cfg["bc"] - cfg["dagger"]) / max(cfg["rl"], 1)),
            )
            if mode != "rl":
                rng = np.random.default_rng([cfg["seed"], index, 811])
                pool = samples + replay
                keep = min(len(pool), cfg["replay"] - len(demonstrations))
                replay = [pool[j] for j in rng.choice(len(pool), keep, replace=False)]
                del pool
            del training, samples
            history.append(metrics["success_rate"])
            if not vision and level < 3 and len(history) >= 4 and np.mean(history[-4:]) >= 0.85:
                level += 1
                history.clear()
            log = dict(update=index, mode=mode, level=level, train=metrics, losses=losses)
            snapshot = dict(spec=spec_for(cfg), config=cfg, update=index, model=model.state_dict())
            if (
                index == 1
                or index % cfg["eval_every"] == 0
                or index == total
                or mode != mode_at(cfg, index + 1)
            ):
                _, val = collect(
                    model, exchange, evaluation_cases(cfg, cfg["validation"]), a.workers
                )
                scores = summarize(val)
                log["validation"] = scores
                score = (scores["success_rate"], scores["mean_return"])
                if best is None or score > best:
                    best = score
                    save(run / "best.pt", snapshot)
            save(
                run / "latest.pt",
                dict(
                    **snapshot,
                    best=best,
                    level=level,
                    hard=hard,
                    history=history[-4:],
                    optimizer=optimizer.state_dict(),
                ),
            )
            with (run / "metrics.jsonl").open("a") as f:
                print(json.dumps(log, allow_nan=False), file=f)
            print(json.dumps(log, allow_nan=False), flush=True)
        if not (run / "test.json").exists():
            winner, ckpt = restore(run / "best.pt", device)
            report = dict(update=ckpt["update"], results={})
            for domain in ("lab", "lab_wide") if a.pack04 else ("mixed", "novel"):
                cases = evaluation_cases(cfg, cfg["episodes"], 0, domain)
                _, trials = collect(winner, exchange, cases, a.workers)
                scores = summarize(trials)
                report["results"][domain] = dict(summary=scores, trials=trials)
                print("test", domain, scores, flush=True)
            write(run / "test.json", report)
    print("Finished", run, "best validation", best, flush=True)


def main():
    import torch

    a = arguments()
    torch.set_num_threads(2)
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device auto or cpu.")
    print("Device", device, "workers", a.workers, flush=True)
    if a.role == "evaluate":
        evaluate(a, device)
    else:
        a.run.mkdir(exist_ok=True, parents=True)
        with (a.run / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(a, device)


if __name__ == "__main__":
    main()
