"""Queue control: submit, list, pause, resume, cancel, retry, continue-from-weights, reorder, run the worker.

    uv run python -m nutrition_ml.queue worker
    uv run python -m nutrition_ml.queue submit --model volume --type simulated --name demo
"""
from __future__ import annotations

import argparse

from .baseline import BaselineError, enqueue_baseline, plan_baseline_jobs
from .simulate import seed_demo
from .store import Store, default_db_path
from .worker import run_worker


def _store(path: str | None) -> Store:
    return Store(path or default_db_path())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Local training queue")
    ap.add_argument("--db", default=None, help="SQLite path (default runs/queue/queue.sqlite)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("worker", help="run one job at a time; recovers interrupted jobs on start")
    sub.add_parser("list")
    sub.add_parser("seed-demo", help="enqueue simulated demo jobs if the queue is empty")
    p = sub.add_parser("submit")
    p.add_argument("--name", default="untitled")
    p.add_argument("--model", choices=("volume", "seg"), required=True)
    p.add_argument("--type", dest="job_type", choices=("from_scratch", "finetune", "simulated"), required=True)
    p.add_argument("--dataset", default="simulated", choices=("simulated", "synthetic", "manifest"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--manifest", default=None)
    p.add_argument("--yolo-data", default=None)
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--confirm-real", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    for name in ("pause", "resume", "cancel", "retry"):
        cmd = sub.add_parser(name)
        cmd.add_argument("job_id")
    cont = sub.add_parser(
        "continue-from-weights",
        help="queue remaining Stage-1 epochs from a stripped checkpoint; not an exact resume",
    )
    cont.add_argument("job_id")
    cont.add_argument("--confirm-real", action="store_true",
                      help="required. Same safety guard as other real manifest jobs.")
    pr = sub.add_parser("priority")
    pr.add_argument("job_id")
    pr.add_argument("value", type=int)
    mv = sub.add_parser("move")
    mv.add_argument("job_id")
    mv.add_argument("direction", choices=("up", "down"))
    b = sub.add_parser("enqueue-baseline", help="queue GTX 1050 Stage-1/Stage-2 baseline jobs; does not train")
    b.add_argument("--confirm-real", action="store_true",
                   help="required. Same safety guard as other real manifest jobs.")
    b.add_argument("--sanity-check", action="store_true", help="1 epoch each, so the dashboard can be watched first")
    b.add_argument("--stages", choices=("seg", "volume", "both"), default="both")
    b.add_argument("--volume-target", choices=("vol1_visual_ml", "vol3_real_ml"), default="vol1_visual_ml")
    b.add_argument("--manifest", default=None)
    b.add_argument("--cache", default=None)
    b.add_argument("--yolo-dir", default=None)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--dry-run", action="store_true", help="print the jobs and exit without writing the queue")
    b.add_argument("--export-yolo", action="store_true",
                   help="build cache/yolo_seg_v1_640 before enqueueing a seg job (needs the SSD cache)")

    args = ap.parse_args(argv)
    store = _store(args.db)
    if args.cmd == "worker":
        run_worker(store)
        return
    if args.cmd == "list":
        for job in store.list_jobs():
            print(f"{job['id']}  {job['status']:10}  p{job['priority']:<3}  {job['model']:6}  "
                  f"{job['job_type']:12}  {job['record']:10}  {job['pct_complete']:.0%}  {job['name']}")
        return
    if args.cmd == "seed-demo":
        ids = seed_demo(store)
        print("seeded" if ids else "queue not empty", *ids)
        return
    if args.cmd == "submit":
        overrides = {}
        for item in args.set:
            key, _, val = item.partition("=")
            if not _:
                raise SystemExit(f"override must look like key=value, got {item!r}")
            overrides[key] = val
        config = {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "manifest": args.manifest, "yolo_data": args.yolo_data, "confirm_real": args.confirm_real,
            "overrides": overrides,
            "sim": {"steps": args.epochs * 8, "step_ms": 200, "n_dishes": 12, "steps_per_epoch": 8}
            if args.job_type == "simulated" else {},
            "synthetic": {"n_dishes": 8, "img_size": 16} if args.dataset == "synthetic" else {},
        }
        job_id = store.submit(name=args.name, model=args.model, job_type=args.job_type, seed=args.seed,
                              dataset_label=args.dataset, config=config, priority=args.priority,
                              split_label=args.dataset, init_checkpoint=args.init_checkpoint)
        print(job_id)
        return
    if args.cmd == "enqueue-baseline":
        try:
            planned = plan_baseline_jobs(
                confirm_real=args.confirm_real, sanity_check=args.sanity_check, stages=args.stages,
                volume_target=args.volume_target, manifest=args.manifest, cache_dir=args.cache,
                yolo_dir=args.yolo_dir, seed=args.seed,
            )
        except BaselineError as exc:
            raise SystemExit(str(exc)) from exc
        if args.dry_run:
            import json
            print(json.dumps(planned, indent=2))
            return
        if args.export_yolo and args.stages in {"seg", "both"}:
            from ..data.export_yolo_seg import export_yolo_seg
            export_yolo_seg(manifest_dir=args.manifest, cache_dir=args.cache, out_dir=args.yolo_dir)
        ids = enqueue_baseline(
            store, confirm_real=args.confirm_real, sanity_check=args.sanity_check, stages=args.stages,
            volume_target=args.volume_target, manifest=args.manifest, cache_dir=args.cache,
            yolo_dir=args.yolo_dir, seed=args.seed,
        )
        print("queued", *ids)
        print("Start the worker / dashboard separately. This command does not train.")
        return
    if args.cmd == "pause":
        print(store.request_pause(args.job_id)["status"])
    elif args.cmd == "resume":
        print(store.resume(args.job_id)["status"])
    elif args.cmd == "cancel":
        print(store.request_cancel(args.job_id)["status"])
    elif args.cmd == "retry":
        try:
            print(store.retry(args.job_id)["status"])
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
    elif args.cmd == "continue-from-weights":
        from .seg_job import queue_continue_from_weights
        try:
            job = queue_continue_from_weights(store, args.job_id, confirm_real=args.confirm_real)
        except (RuntimeError, KeyError) as exc:
            raise SystemExit(str(exc)) from exc
        print(job["status"])
        print("continuation from weights only; not an exact resume")
    elif args.cmd == "priority":
        print(store.set_priority(args.job_id, args.value)["priority"])
    elif args.cmd == "move":
        print(store.move(args.job_id, args.direction)["position"])


if __name__ == "__main__":
    main()
