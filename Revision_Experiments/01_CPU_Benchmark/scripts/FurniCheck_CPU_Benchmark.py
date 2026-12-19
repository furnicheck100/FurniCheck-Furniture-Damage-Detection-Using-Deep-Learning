"""
FurniCheck / Comment 4: reproducible CPU-only latency benchmark.
Reads the existing locked model artifacts; never trains or writes to their folder.
Use the original Python environment used by the VS Code training notebook.
Run --check first, then run the benchmark with --preprocessed (ZIP or folder).
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

# Importing the original inference module must not create a __pycache__ in Training.
sys.dont_write_bytecode = True
NAMES = ("M0", "M1", "M2", "M3", "M4")
LABELS = {
    "M0": "DINOv2 + LR",
    "M1": "DINOv2 + CLIP concatenation + LR",
    "M2": "DINOv2 + CLIP adaptive fusion",
    "M3": "MobileNetV3-Large without KD",
    "M4": "MobileNetV3-Large with KD",
}
EXPECTED_PARAMS = {
    "M0": 86_582_017, "M1": 172_775_169, "M2": 172_904_899,
    "M3": 2_972_913, "M4": 2_972_913,
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_locked_models(root, verify=True):
    # The exact mapping used in notebook Section 8:
    # M2 uses the final M1 DINO resolution and representation.
    for rel in ("configs/locked_config.json", "configs/training_config.json",
                "inference/furniture_inference.py", "inference/furniture_preprocessing.py"):
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Missing required file: {root / rel}")
    lock = read_json(root / "configs/locked_config.json")
    config = read_json(root / "configs/training_config.json")
    payload = {k: v for k, v in lock.items() if k != "lock_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    if digest != lock.get("lock_sha256"):
        raise ValueError("Locked configuration SHA-256 mismatch. Stop: do not retrain or recreate the lock.")
    base = lock["baseline_selection"]
    kd = lock["distillation"]
    dummy = {"dino_ckpt": config["dino_ckpt"], "clip_ckpt": config["clip_ckpt"]}
    def teacher(kind, selection, use_clip, artifact):
        return dict(model_kind=kind, teacher=dict(
            res=int(selection["res"]), rep=selection["rep"], use_clip=use_clip,
            artifact=artifact, **dummy))
    specs = {
        "M0": teacher("lr", base["M0"], False, "models/M0_lr.joblib"),
        "M1": teacher("lr", base["M1"], True, "models/M1_lr.joblib"),
        "M2": teacher("fusion", base["M1"], True, "models/M2_fusion.pt"),
        "M3": dict(model_kind="student", student=dict(weights=f"models/students/{kd['m3_tag']}.pt")),
        "M4": dict(model_kind="student", student=dict(weights=f"models/students/{kd['m4_tag']}.pt")),
    }
    hashes = {}
    for model, spec in specs.items():
        rel = spec["student"]["weights"] if spec["model_kind"] == "student" else spec["teacher"]["artifact"]
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"{model}: missing {path}")
        expected = lock["artifact_sha256"].get(rel)
        if not expected:
            # Tolerate Windows-style slashes in the recorded lock key, not absent hashes.
            expected = next((v for k, v in lock["artifact_sha256"].items()
                             if k.replace("\\", "/") == rel), None)
        if not expected:
            raise ValueError(f"{model}: artifact hash absent in locked configuration")
        if verify:
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"{model}: checkpoint hash mismatch: {path}")
        hashes[model] = {"artifact": rel, "sha256": expected}
    return specs, hashes, digest


def read_prepared_photo(source):
    """
    Reproduce Section 8's batch-one input: metadata sorted by image_id,
    first image from train+val (development). Read just two PNGs.
    No original test image is inspected. No dataset extraction is needed for ZIP.
    """
    def select(csv_bytes):
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        dev = sorted((r for r in rows if r["split"] in ("train", "val")),
                     key=lambda r: r["image_id"])
        if not dev:
            raise ValueError("No train/val images in preprocessing metadata")
        return dev[0]
    source = Path(source)
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            members = {name.replace("\\", "/"): name for name in z.namelist()}
            entries = [name for name in members if PurePosixPath(name).name == "metadata.csv"
                       and "__MACOSX" not in name]
            if len(entries) != 1:
                raise ValueError(f"Expected exactly one metadata.csv in {source}, found {len(entries)}")
            meta_file = entries[0]
            r = select(z.read(members[meta_file]))
            prefix = PurePosixPath(meta_file).parent
            blobs = {}
            for size in (224, 448):
                rel = str(prefix / r[f"path_{size}"].replace("\\", "/"))
                if rel not in members:
                    raise FileNotFoundError(f"Preprocessed image absent in ZIP: {rel}")
                blobs[size] = z.read(members[rel])
    elif source.is_dir():
        root = source
        if not (root / "metadata.csv").is_file():
            candidates = [p for p in root.iterdir() if p.is_dir() and (p / "metadata.csv").is_file()]
            if len(candidates) != 1:
                raise FileNotFoundError(f"Expected metadata.csv under {root}")
            root = candidates[0]
        r = select((root / "metadata.csv").read_bytes())
        blobs = {size: (root / r[f"path_{size}"].replace("\\", "/")).read_bytes() for size in (224, 448)}
    else:
        raise FileNotFoundError(f"Preprocessed ZIP/folder does not exist: {source}")
    from PIL import Image
    for size, blob in blobs.items():
        with Image.open(io.BytesIO(blob)) as image:
            if image.size != (size, size):
                raise ValueError(f"Incorrect prepared image dimensions: {image.size}; expected {size}x{size}")
            image.verify()
    input_info = {
        "source": str(source.resolve()),
        "kind": "original_first_development_photo",
        "image_id": r["image_id"],
        "split": r["split"],
        "sha256_prepared": {str(s): hashlib.sha256(b).hexdigest() for s, b in blobs.items()},
    }
    return blobs, input_info


def make_order(sessions, seed):
    # Balanced positions in every block of five sessions. Seed is recorded.
    rnd = random.Random(seed)
    out = []
    while len(out) < sessions:
        base = list(NAMES)
        rnd.shuffle(base)
        block = [base[i:] + base[:i] for i in range(len(base))]
        rnd.shuffle(block)
        out.extend(block)
    return out[:sessions]


def metrics(values):
    values = sorted(float(x) for x in values)
    def percentile(p):
        index = (len(values) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    q1, med, q3 = percentile(.25), percentile(.5), percentile(.75)
    return med, q1, q3, q3 - q1


def verify_dependencies():
    required = ("torch", "torchvision", "transformers", "numpy", "PIL", "joblib", "sklearn", "threadpoolctl")
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError(f"Missing Python dependencies: {', '.join(missing)}. "
                           "Activate the original notebook's Python environment; do not retrain.")
    print("Required Python packages found.")


def setup_env(threads, allow_download):
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = str(threads)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["CUDA_VISIBLE_DEVICES"] = ""
    if not allow_download:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def session_worker(args):
    """One single independent process runs every model once in its designated order."""
    import gc
    import numpy as np
    import torch
    import torchvision
    import transformers
    import sklearn
    import joblib
    from threadpoolctl import threadpool_limits
    from PIL import Image

    root = Path(args.root).resolve()
    specs, _, _ = read_locked_models(root, verify=False)
    model_order = args.order.split(",")
    if sorted(model_order) != sorted(NAMES):
        raise ValueError("Internal error: invalid session order")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    sys.path.insert(0, str(root / "inference"))
    import furniture_inference as fi

    blobs, input_info = read_prepared_photo(args.preprocessed)
    batches = {}
    for s, blob in blobs.items():
        with Image.open(io.BytesIO(blob)) as image:
            arr = np.asarray(image.convert("RGB")).copy()
        batches[s] = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
        assert batches[s].dtype == torch.uint8 and tuple(batches[s].shape) == (1, 3, s, s)

    raw, rows, signatures = [], [], {}
    environment = {
        "machine": platform.node(), "os": platform.platform(), "cpu": platform.processor(),
        "cpu_identifier": os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "logical_cpus": os.cpu_count(), "python": platform.python_version(),
        "python_executable": sys.executable, "torch": str(torch.__version__),
        "torchvision": torchvision.__version__, "transformers": transformers.__version__,
        "sklearn": sklearn.__version__, "joblib": joblib.__version__, "numpy": np.__version__,
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "batch_size": 1, "input_dtype": "uint8", "model_dtype": "float32 (original LR path retained)",
        "scope": "original FurniturePredictor.logits_from_tensors; prepared image to raw logits",
        "excluded": "model loading, image decoding/resizing, input preparation, calibration, referral and web overhead",
    }

    with threadpool_limits(limits=args.threads):
        for pos, name in enumerate(model_order, 1):
            print(f"Session {args.session}: model {pos}/5 — {name} {LABELS[name]}", flush=True)
            gc.collect()
            pred = fi.FurniturePredictor(root, device="cpu", cfg=specs[name])
            modules = (
                [pred.net] if pred.kind == "student" else
                [pred.dino] + ([pred.clip] if pred.clip is not None else [])
                + ([pred.net] if pred.kind == "fusion" else [])
            )
            for module in modules:
                module.eval()
            count = sum(p.numel() for m in modules for p in m.parameters())
            if pred.kind == "lr":
                lr = pred.pipe.named_steps["logisticregression"]
                count += lr.coef_.size + lr.intercept_.size
            if count != EXPECTED_PARAMS[name]:
                raise ValueError(f"{name}: parameter count {count} differs from the locked notebook's {EXPECTED_PARAMS[name]}")
            if pred.kind == "student":
                signatures[name] = [(k, tuple(v.shape), str(v.dtype))
                                    for k, v in pred.net.state_dict().items()]
            # Exactly the single-image prepared-tensor path in Section 8; same tensor
            # across all repetitions and models at the required resolution.
            batch = {size: batches[size] for size in pred.sizes}
            def call():
                return pred.logits_from_tensors(batch)
            # First verification output and warm-up are NOT measured.
            with torch.inference_mode():
                test = np.asarray(call())
                if test.size != 1 or not np.isfinite(test).all():
                    raise RuntimeError(f"{name}: invalid output for fixed development image")
                for _ in range(args.warmup):
                    call()
                timings = []
                for i in range(args.repeats):
                    t0 = time.perf_counter_ns()
                    call()
                    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000
                    timings.append(elapsed_ms)
                    raw.append(dict(session=args.session, order_position=pos,
                                    model=name, iteration=i+1, latency_ms=elapsed_ms))
            med, q1, q3, iqr = metrics(timings)
            rows.append(dict(session=args.session, order_position=pos, model=name,
                             model_name=LABELS[name], params_total=count,
                             warmups=args.warmup, timed_runs=args.repeats,
                             median_ms=med, q1_ms=q1, q3_ms=q3, iqr_ms=iqr))
            print(f"  Median {med:.3f} ms | Q1 {q1:.3f} | Q3 {q3:.3f}", flush=True)
            del call, batch, modules, pred
            if args.session_pause > 0:
                time.sleep(args.session_pause)

    if signatures.get("M3") != signatures.get("M4"):
        raise RuntimeError("M3 and M4 parameter/buffer architecture signatures differ")
    out = Path(args.run_dir)
    write_csv(out / f"session_{args.session:02d}_raw.csv", raw)
    write_csv(out / f"session_{args.session:02d}_summary.csv", rows)
    write_json(out / f"session_{args.session:02d}_environment.json",
               {"environment": environment, "input": input_info,
                "M3_M4_architecture_equal": True, "order": model_order})


def summarize(run_dir, sessions, repeats):
    raw, session_rows, environments = [], [], []
    for i in range(1, sessions+1):
        raw.extend(read_csv(run_dir / f"session_{i:02d}_raw.csv"))
        session_rows.extend(read_csv(run_dir / f"session_{i:02d}_summary.csv"))
        environments.append(read_json(run_dir / f"session_{i:02d}_environment.json"))
    assert len(raw) == sessions * len(NAMES) * repeats, "Incomplete raw results"
    assert len(session_rows) == sessions * len(NAMES), "Incomplete session summaries"
    if any(e["environment"] != environments[0]["environment"] or e["input"] != environments[0]["input"]
           for e in environments):
        raise RuntimeError("Benchmark environment or input changed across sessions")
    if not all(e["M3_M4_architecture_equal"] for e in environments):
        raise RuntimeError("Student architecture comparison failed")
    results, paired = [], []
    medians = {}
    for name in NAMES:
        rs = [r for r in session_rows if r["model"] == name]
        assert len(rs) == sessions and len({r["session"] for r in rs}) == sessions
        med, q1, q3, iqr = metrics([float(r["median_ms"]) for r in rs])
        medians[name] = med
        results.append(dict(model=name, model_name=LABELS[name], sessions=sessions,
                            timed_runs_per_session=repeats, median_cpu_ms=med,
                            q1_cpu_ms=q1, q3_cpu_ms=q3, iqr_cpu_ms=iqr))
    idx = {(r["session"], r["model"]): float(r["median_ms"]) for r in session_rows}
    for s in range(1, sessions+1):
        m3, m4 = idx[(str(s), "M3")], idx[(str(s), "M4")]
        paired.append(dict(session=s, m3_median_ms=m3, m4_median_ms=m4, m4_minus_m3_ms=m4-m3))
    dm, q1, q3, diqr = metrics([r["m4_minus_m3_ms"] for r in paired])
    write_csv(run_dir / "raw_timings.csv", raw)
    write_csv(run_dir / "session_medians.csv", session_rows)
    write_csv(run_dir / "cpu_benchmark_summary.csv", results)
    write_csv(run_dir / "paired_student_timings.csv", paired)
    write_json(run_dir / "benchmark_environment.json", environments[0]["environment"])
    write_json(run_dir / "paired_student_summary.json",
               dict(m4_minus_m3_median_ms=dm, q1_ms=q1, q3_ms=q3, iqr_ms=diqr,
                    teacher_M1_to_student_M4_speedup_ratio=medians["M1"]/medians["M4"],
                    note="Descriptive variability only; no claim that KD changed architecture or CPU speed."))
    print("\nCPU LATENCY — median of independent session medians; IQR across sessions")
    print(f"{'Model':<7}{'Median ms':>12}{'Q1 ms':>12}{'Q3 ms':>12}{'IQR ms':>12}")
    for r in results:
        print(f"{r['model']:<7}{r['median_cpu_ms']:>12.3f}{r['q1_cpu_ms']:>12.3f}"
              f"{r['q3_cpu_ms']:>12.3f}{r['iqr_cpu_ms']:>12.3f}")
    print(f"\nResults saved: {run_dir}")
    print("Send cpu_benchmark_summary.csv, session_medians.csv, raw_timings.csv, "
          "benchmark_config.json and benchmark_environment.json for report revisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=r"D:\Furniture_Damage_Detection_Training")
    parser.add_argument("--preprocessed", default=r"D:\Furniture_Damage_Detection_Preprocessed", help="Preprocessed dataset ZIP or extracted folder, used for original development input.")
    parser.add_argument("--output", default=r"D:\FurniCheck_CPU_Benchmark_Results")
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-pause", type=float, default=2.0)
    parser.add_argument("--check", action="store_true", help="Verify paths, lock and checkpoints, dependencies and optional input; do not benchmark.")
    parser.add_argument("--allow-download", action="store_true", help="Permit original Hugging Face model loader to access network if original cache is missing.")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--session", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--order", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker:
        session_worker(args)
        return
    if args.sessions < 5 or args.warmup < 1 or args.repeats < 1 or args.threads < 1:
        parser.error("At least five sessions, positive warmup/repeats/threads required.")
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Training must be extracted as a real folder: {root}")
    specs, hashes, lock_digest = read_locked_models(root, verify=True)
    print(f"Verified locked configuration and all five original checkpoint hashes in {root}.", flush=True)
    for name in NAMES:
        print(f"  {name} — {LABELS[name]}: {hashes[name]['artifact']}")
    verify_dependencies()
    input_info = None
    if args.preprocessed:
        _, input_info = read_prepared_photo(Path(args.preprocessed).resolve())
        print(f"Verified original first development photograph: {input_info['image_id']} ({input_info['split']}).", flush=True)
    if args.check:
        print("PRECHECK PASSED. No benchmarks run and no training files modified.")
        if not args.preprocessed:
            print("For the benchmark itself, provide --preprocessed with the real preprocessed ZIP/folder.")
        return
    if not args.preprocessed:
        parser.error("--preprocessed is required: use the same development photo as notebook Section 8.")
    output = Path(args.output).resolve()
    if output == root or root in output.parents:
        raise ValueError("Choose an output folder outside the original training folder.")
    output.mkdir(parents=True, exist_ok=True)
    run_dir = output / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(exist_ok=False)
    orders = make_order(args.sessions, args.seed)
    write_json(run_dir / "benchmark_config.json", {
        "training_root": str(root), "lock_sha256": lock_digest,
        "model_configurations": specs, "verified_artifacts": hashes,
        "session_count": args.sessions, "warmup_calls": args.warmup,
        "extra_verification_calls_before_warmup": 1, "timed_runs_per_model_per_session": args.repeats,
        "threads": args.threads, "torch_interop_threads": 1, "order_seed": args.seed,
        "pause_seconds_between_models_and_sessions": args.session_pause,
        "input": input_info, "offline_backbone_loading": not args.allow_download,
        "inference_path": "FurniturePredictor.logits_from_tensors (Section 8 original path)",
        "summary_definition": "median of per-session medians; Q1/Q3 linear interpolated percentiles across session medians; IQR=Q3-Q1",
    })
    write_csv(run_dir / "session_order.csv", [dict(session=i+1, order=",".join(order))
                                              for i, order in enumerate(orders)])
    print(f"\nOutput: {run_dir}\nRunning {args.sessions} fresh CPU processes. "
          "Keep the computer plugged in, use the same power mode, and avoid other intensive processes.", flush=True)
    env = setup_env(args.threads, args.allow_download)
    script = str(Path(__file__).resolve())
    for i, order in enumerate(orders, 1):
        cmd = [sys.executable, script, "--_worker", "--root", str(root),
               "--preprocessed", str(Path(args.preprocessed).resolve()), "--session", str(i),
               "--order", ",".join(order), "--run-dir", str(run_dir),
               "--threads", str(args.threads), "--warmup", str(args.warmup),
               "--repeats", str(args.repeats), "--seed", str(args.seed),
               "--session-pause", str(args.session_pause)]
        result = subprocess.run(cmd, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"Session {i} failed (exit {result.returncode}). "
                               f"Partial session files are retained in {run_dir}; do not report them as the final benchmark.")
        if args.session_pause > 0:
            time.sleep(args.session_pause)
    summarize(run_dir, args.sessions, args.repeats)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"\nBENCHMARK STOPPED: {exc}", file=sys.stderr)
        sys.exit(1)
