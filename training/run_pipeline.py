"""Resumable end-to-end CLI runner for Project Biscuit 116M.

Runs pre-flight unit tests, VRAM-aware synthetic dataset generation, all
training/QAT/GRPO/export stages (0, 1, 2, 3, 4a, 4b, 5, 6), and packages
``biscuit_release_artifacts.tar.gz`` with clean ``STAGE_DONE:<stage>`` markers
and ``PIPELINE_COMPLETE`` so Colab Terminal logs stay completely readable.

Usage:
    python3 -u -m training.run_pipeline --work-dir /content/biscuit-slm
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Optional, Sequence

from .synth_dataset import get_cuda_vram_gib

STAGES = ("0", "1", "2", "3", "4a", "4b", "5", "6")
RELEASE_FILES = (
    "biscuit-116m-q4_0.bsct",
    "biscuit-116m-i2.bsct",
    "ablation_results.json",
    "ablation_report.md",
    "parity_ref.json",
)


def _run_cmd(cmd: Sequence[str]) -> None:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr, env=env)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def _ablation_runs(work_dir: Path) -> dict:
    p = work_dir / "ablation_results.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("runs", {})
    except Exception:
        return {}


def _stage_complete(work_dir: Path, stage: str) -> bool:
    runs = _ablation_runs(work_dir)
    if stage == "0":
        return "S0_270M_BF16" in runs and "S0_270M_Q4_PTQ_Q5act" in runs
    if stage == "1":
        return (work_dir / "stage1_pruned" / "config.json").exists() and "S1_116M_Pruned_BF16" in runs
    if stage == "2":
        return (work_dir / "stage2_sft" / "config.json").exists() and "S2_116M_SFT_BF16" in runs
    if stage == "3":
        return (
            (work_dir / "stage3_kd" / "config.json").exists()
            and (work_dir / "teacher_top32_cache.pt").exists()
            and "S3_116M_SelectiveKD_BF16" in runs
        )
    if stage == "4a":
        return (work_dir / "stage4a_q4_0_qat" / "config.json").exists() and "S4A_Q4_0_QAT_Q5act" in runs
    if stage == "4b":
        return (work_dir / "stage4b_i2_qat" / "config.json").exists() and "S4B_I2_QAT_Q5act" in runs
    if stage == "5":
        return (
            (work_dir / "stage5_q4_0_grpo" / "config.json").exists()
            and (work_dir / "stage5_i2_grpo" / "config.json").exists()
            and "S5_Q4_0_GRPO_Q5act" in runs
            and "S5_I2_GRPO_Q5act" in runs
        )
    if stage == "6":
        return (
            all((work_dir / name).exists() for name in RELEASE_FILES)
            and "S6_Q4_0_GRPO_FSM" in runs
            and "S6_I2_GRPO_FSM" in runs
        )
    return False


def _synth_complete(data_dir: Path) -> bool:
    cur = data_dir / "train_curated.jsonl"
    rl = data_dir / "rl_prompts.jsonl"
    st = data_dir / "synth_stats.json"
    if not (cur.exists() and rl.exists() and st.exists()):
        return False
    stats = json.loads(st.read_text(encoding="utf-8"))
    return stats.get("eval_overlap_train") == 0 and stats.get("eval_overlap_rl") == 0


def _package_release(work_dir: Path, bundle_out: Path) -> None:
    work_tar = work_dir / "biscuit_release_artifacts.tar.gz"
    with tarfile.open(work_tar, "w:gz") as tf:
        for fname in RELEASE_FILES:
            fpath = work_dir / fname
            if fpath.exists():
                tf.add(fpath, arcname=fname)
                print(f"[pack] {fname}: {fpath.stat().st_size / (1024 * 1024):.2f} MiB", flush=True)
            else:
                raise FileNotFoundError(f"Missing release artifact: {fpath}")
    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    if bundle_out.resolve() != work_tar.resolve():
        shutil.copy2(work_tar, bundle_out)
    print(f"[pack] bundle ready: {bundle_out} ({bundle_out.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Resumable Project Biscuit 116M end-to-end runner.")
    p.add_argument("--work-dir", default="/content/biscuit-slm")
    p.add_argument("--data-dir", default=None, help="Defaults to <work-dir>/data")
    p.add_argument("--teacher-model", default="auto")
    p.add_argument("--train-prompts", type=int, default=0, help="0 = auto (1200 on <20 GiB, 2400 on >=20 GiB)")
    p.add_argument("--rl-prompts", type=int, default=0, help="0 = auto (300 on <20 GiB, 600 on >=20 GiB)")
    p.add_argument("--bundle-out", default="/content/biscuit_release_artifacts.tar.gz")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args(argv)

    t_all = time.time()
    work_dir = Path(args.work_dir)
    data_dir = Path(args.data_dir) if args.data_dir else work_dir / "data"
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    vram_gib = get_cuda_vram_gib()
    is_small_gpu = 0.0 < vram_gib < 20.0
    train_n = args.train_prompts if args.train_prompts > 0 else (1200 if is_small_gpu else 2400)
    rl_n = args.rl_prompts if args.rl_prompts > 0 else (300 if is_small_gpu else 600)
    print(
        f"[init] VRAM={vram_gib:.1f} GiB | small_gpu={is_small_gpu} | "
        f"train_prompts={train_n} | rl_prompts={rl_n} | work_dir={work_dir}",
        flush=True,
    )

    if not args.skip_tests:
        t0 = time.time()
        _run_cmd([sys.executable, "-m", "unittest", "discover", "-s", "training", "-v"])
        print(f"STAGE_DONE:tests ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    if not args.no_resume and _synth_complete(data_dir):
        print(f"[resume] Skipping synth (verified outputs exist in {data_dir})", flush=True)
    else:
        _run_cmd([
            sys.executable, "-u", "-m", "training.synth_dataset",
            "--output-dir", str(data_dir),
            "--teacher-model", args.teacher_model,
            "--train-prompts", str(train_n),
            "--rl-prompts", str(rl_n),
            "--batch-size", "12" if is_small_gpu else "24",
            "--min-reward", "0.90",
        ])
        stats = json.loads((data_dir / "synth_stats.json").read_text(encoding="utf-8"))
        if stats.get("eval_overlap_train", 1) != 0 or stats.get("eval_overlap_rl", 1) != 0:
            raise RuntimeError(f"Eval leakage detected in synth_stats.json: {stats}")
    print(f"STAGE_DONE:synth ({time.time() - t0:.1f}s)", flush=True)

    for st in STAGES:
        t0 = time.time()
        if not args.no_resume and _stage_complete(work_dir, st):
            print(f"[resume] Skipping stage {st} (verified outputs exist)", flush=True)
        else:
            cmd: List[str] = [
                sys.executable, "-u", "-m", "training.distill_qat_grpo",
                "--stage", st,
                "--work-dir", str(work_dir),
                "--data-dir", str(data_dir),
                "--teacher-model", args.teacher_model,
            ]
            if st == "3":
                cmd += ["--teacher-batch-size", "2" if is_small_gpu else "4"]
            _run_cmd(cmd)
        print(f"STAGE_DONE:{st} ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    bundle_out = Path(args.bundle_out)
    if not bundle_out.parent.exists():
        bundle_out = work_dir / "biscuit_release_artifacts.tar.gz"
    _package_release(work_dir, bundle_out)
    print(f"STAGE_DONE:package ({time.time() - t0:.1f}s)", flush=True)
    print(f"PIPELINE_COMPLETE ({(time.time() - t_all) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
