"""Persistent, simulation-only MuJoCo workers. The parent owns the policy and CUDA."""

import multiprocessing as mp
import traceback
from contextlib import contextmanager

from yam_r2s.simulation.packing import Packing


def _worker(conn, layout, domain, conditioned):
    views = None
    try:
        task = Packing(layout, domain, conditioned)
        while True:
            request = conn.recv()
            if request is None:
                break
            op, x = request
            if op == "reset":
                result = task.reset(*x)
            elif op == "step":
                result = task.step(x)
            elif op == "skill_views":
                if views is None:
                    from yam_r2s.legacy.skill_views import SkillViews

                    views = SkillViews(task)
                result = views.capture(task)
            elif op == "student_step":
                action, xy = x
                if xy is None:
                    raise ValueError("A student step requires a visual estimate")
                result = task.step(action, observed_xy=xy)
            else:
                raise ValueError(f"Unknown worker operation {op}")
            conn.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if views is not None:
            views.renderer.close()
        conn.close()


@contextmanager
def workers(layout, count, domain="fixed", conditioned=False, *, worker=_worker):
    ctx = mp.get_context("spawn")
    processes = []
    pipes = []

    def exchange(indices, op, items):
        for i, x in zip(indices, items, strict=True):
            pipes[i].send((op, x))
        results = []
        for i in indices:
            if not pipes[i].poll(180):
                raise TimeoutError(f"MuJoCo worker {i} timed out")
            ok, result = pipes[i].recv()
            if not ok:
                raise RuntimeError(result)
            results.append(result)
        return results

    try:
        for _ in range(count):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child, layout, domain, conditioned), daemon=True)
            p.start()
            child.close()
            pipes.append(parent)
            processes.append(p)
        yield exchange
    finally:
        for conn in pipes:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for proc in processes:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
                proc.join()
