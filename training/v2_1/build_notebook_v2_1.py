"""Generate self-contained ``training/v2_1/biscuit_v2_1_colab.ipynb`` for H100/A100."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_NOTEBOOK = Path(__file__).resolve().parent / "biscuit_v2_1_colab.ipynb"

BUNDLE_FILES: Tuple[str, ...] = (
    "training/__init__.py",
    "training/bsct_format.py",
    "training/build_eval_suite.py",
    "training/distill_qat_grpo.py",
    "training/fsm_mask.py",
    "training/persona.py",
    "training/synth_dataset.py",
    "training/tools_spec.py",
    "training/verifiers.py",
    "training/vocab_surgery.py",
    "training/data/eval_400.jsonl",
    "training/v2/__init__.py",
    "training/v2/bsct_v2.py",
    "training/v2/eval_world_100.py",
    "training/v2/qwen3_format.py",
    "training/v2/train_qwen3_v2.py",
    "training/v2/vocab_surgery_qwen3.py",
    "training/v2/data/eval_world_100.jsonl",
    "training/v2_1/__init__.py",
    "training/v2_1/README.md",
    "training/v2_1/bsct_v2_1.py",
    "training/v2_1/build_dataset_v2_1.py",
    "training/v2_1/eval_v2_1.py",
    "training/v2_1/qwen3_format_v2_1.py",
    "training/v2_1/test_v2_1.py",
    "training/v2_1/train_v2_1.py",
    "training/v2_1/data/eval_commonsense_50.jsonl",
    "training/v2_1/data/eval_search_calib_50.jsonl",
    "training/v2_1/data/eval_absurd_deflect_30.jsonl",
    "training/v2_1/data/eval_tool_60.jsonl",
)


def make_bundle_b64() -> Tuple[str, int]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for rel in BUNDLE_FILES:
            fpath = REPO_ROOT / rel
            if not fpath.exists():
                raise FileNotFoundError(f"Missing bundle file: {fpath}")
            tf.add(fpath, arcname=rel)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw)


def _lines(src: str) -> list[str]:
    return [line + "\n" for line in src.splitlines()]


def build_notebook() -> Path:
    b64, raw_bytes = make_bundle_b64()
    # Wrap base64 at 100 chars per line for clean diffs & readability in Gist/Colab
    b64_wrapped = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _lines(
                "# Project Biscuit v2.1 — `Qwen3-474M` Post-Training Pipeline (H100 / A100)\n\n"
                "**100% self-contained Colab notebook** (embeds all code & eval suites; zero uploads required).\n\n"
                "Target hardware: **H100-80GB / A100-80GB** (~15–20 min total wall time, `bf16` full-parameter SFT + frozen KL anchor `λ=0.15`).\n"
                "Automatically falls back to **Rank-64 LoRA (`r=64, alpha=128`)** if VRAM < 35 GiB (L4/T4).\n\n"
                "### Pipeline Stages\n"
                "0. **Vocab Surgery**: `Qwen/Qwen3-0.6B` (`151,936 -> 32,768` = `474M`), preserving all 256 byte pieces & 9 special/tool tokens\n"
                "1. **SFT + KL Anchor (`λ=0.15`)**: Full-parameter (or Rank-64 LoRA fallback) on ~3,028 leak-free examples (commonsense, calibrated `web_search`, grounded abstention, Poke-style absurd deflections, multi-arg ring, bill-splitting math, replay)\n"
                "2. **KL Self-Distilled Mixed-Precision QAT**: `Q8_0` sensitive layers (embed, lm_head, layers `0–2` & `25–27`) + `Q4_0` middle layers (`3–24`), evaluated side-by-side vs pure `Q4_0`\n"
                "3. **Verifiable-Only GRPO (`G=8, kl=0.10`)**: 600 prompts across all 6 tools, search calibration, abstention & absurd deflections + automatic promotion gate\n"
                "4. **Eval Gate, Showcase & Exports**: 6-tool FSM eval across **290 cases**, 12-prompt live showcase, and BSCT exports:\n"
                "   - `biscuit-qwen3-474m-v2_1-q4_0.bsct` (`~255 MiB`, unmodified `engine/src/bsct.c` OK)\n"
                "   - `biscuit-qwen3-474m-v2_1-headq8.bsct` (`~271 MiB`, unmodified `engine/src/bsct.c` OK)\n"
                "   - `biscuit-qwen3-474m-v2_1-mixed.bsct` (`~316 MiB`, native `BSCT_TQF_PER_TENSOR_Q8` in `engine/src/bsct.c`)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 1: Check GPU, configure dirs, install dependencies\n"
                "import os, subprocess, sys\n"
                "os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')\n\n"
                "def run_live(cmd):\n"
                "    env = dict(os.environ)\n"
                "    env['PYTHONUNBUFFERED'] = '1'\n"
                "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
                "    for line in p.stdout:\n"
                "        print(line, end='', flush=True)\n"
                "    rc = p.wait()\n"
                "    if rc != 0:\n"
                "        raise RuntimeError(f'Command failed (rc={rc}): {cmd}')\n\n"
                "run_live(['nvidia-smi'])\n"
                "REPO_DIR = '/content/biscuit_v2_1_repo'\n"
                "WORK_DIR = '/content/biscuit-v2-1'\n"
                "DATA_DIR = os.path.join(REPO_DIR, 'training', 'v2_1', 'data')\n"
                "os.makedirs(REPO_DIR, exist_ok=True)\n"
                "os.makedirs(WORK_DIR, exist_ok=True)\n\n"
                "run_live([\n"
                "    sys.executable, '-m', 'pip', 'install', '-q',\n"
                "    'transformers>=4.51.0,<5.0.0', 'peft>=0.14.0', 'accelerate>=1.0.0',\n"
                "    'safetensors>=0.4.5', 'huggingface_hub>=0.27.0', 'tqdm>=4.66.0',\n"
                "    'tokenizers>=0.21.0', 'regex>=2024.0.0', 'numpy>=1.26.0',\n"
                "])\n\n"
                "import torch\n"
                "assert torch.cuda.is_available(), 'Enable GPU runtime (H100 / A100 recommended)!'\n"
                "props = torch.cuda.get_device_properties(0)\n"
                "vram = props.total_memory / (1024**3)\n"
                "mode = 'full SFT (bf16)' if vram >= 35.0 else 'rank-64 LoRA fallback'\n"
                "print(f'GPU: {props.name} | VRAM: {vram:.1f} GiB | Mode: {mode} | PyTorch {torch.__version__}', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                f"# Cell 2: Extract embedded training/v2_1 bundle ({raw_bytes / 1024:.1f} KiB tar.gz) & run unit tests\n"
                "import base64, io, os, sys, tarfile\n\n"
                "BUNDLE_B64 = \"\"\"\n"
                f"{b64_wrapped}\n"
                "\"\"\"\n"
                "raw = base64.b64decode(''.join(BUNDLE_B64.split()))\n"
                "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:\n"
                "    tf.extractall(REPO_DIR)\n"
                "os.chdir(REPO_DIR)\n"
                "if REPO_DIR not in sys.path:\n"
                "    sys.path.insert(0, REPO_DIR)\n"
                "print(f'Extracted bundle ({len(raw)/1024:.1f} KiB) -> {REPO_DIR}', flush=True)\n"
                "run_live([sys.executable, '-m', 'unittest', 'training/v2_1/test_v2_1.py', '-v'])"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 3: Build leak-free v2.1 training dataset (~3,028 examples) & 600 GRPO prompts\n"
                "import json, os, sys\n"
                "os.chdir(REPO_DIR)\n"
                "run_live([sys.executable, '-u', '-m', 'training.v2_1.build_dataset_v2_1', '--output-dir', DATA_DIR])\n"
                "stats = json.loads(open(os.path.join(DATA_DIR, 'dataset_stats_v2_1.json')).read())\n"
                "assert stats['eval_overlap_train'] == 0 and stats['eval_overlap_rl'] == 0, 'Eval leak detected!'\n"
                "print('Verified 0 eval overlap across all 6 eval suites!', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 4: Stage 0 — Vocab Surgery (Qwen3-0.6B -> 474M, 32,768 tokens)\n"
                "import os, sys, time\n"
                "os.chdir(REPO_DIR)\n"
                "t0 = time.time()\n"
                "run_live([sys.executable, '-u', '-m', 'training.v2_1.train_v2_1', '--stage', '0', '--work-dir', WORK_DIR, '--data-dir', DATA_DIR])\n"
                "print(f'Stage 0 finished in {(time.time()-t0)/60:.1f} min', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 5: Stage 1 — Full-Parameter SFT (or Rank-64 LoRA fallback) + Frozen-Base KL (lambda=0.15)\n"
                "import os, sys, time\n"
                "os.chdir(REPO_DIR)\n"
                "t0 = time.time()\n"
                "run_live([\n"
                "    sys.executable, '-u', '-m', 'training.v2_1.train_v2_1',\n"
                "    '--stage', '1', '--work-dir', WORK_DIR, '--data-dir', DATA_DIR,\n"
                "    '--sft-kl-beta', '0.15', '--sft-epochs', '3',\n"
                "])\n"
                "print(f'Stage 1 finished in {(time.time()-t0)/60:.1f} min', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 6: Stage 2 — KL Self-Distilled Mixed-Precision QAT (Q8 sensitive + Q4 middle)\n"
                "import os, sys, time\n"
                "os.chdir(REPO_DIR)\n"
                "t0 = time.time()\n"
                "run_live([\n"
                "    sys.executable, '-u', '-m', 'training.v2_1.train_v2_1',\n"
                "    '--stage', '2', '--work-dir', WORK_DIR, '--data-dir', DATA_DIR,\n"
                "    '--qat-profile', 'mixed', '--qat-epochs', '2',\n"
                "])\n"
                "print(f'Stage 2 finished in {(time.time()-t0)/60:.1f} min', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 7: Stage 3 — Verifiable-Only GRPO (G=8, kl_beta=0.10) + Automatic 5-Suite Gate\n"
                "import os, sys, time\n"
                "os.chdir(REPO_DIR)\n"
                "t0 = time.time()\n"
                "run_live([\n"
                "    sys.executable, '-u', '-m', 'training.v2_1.train_v2_1',\n"
                "    '--stage', '3', '--work-dir', WORK_DIR, '--data-dir', DATA_DIR,\n"
                "    '--grpo-group-size', '8', '--grpo-kl-beta', '0.10',\n"
                "])\n"
                "print(f'Stage 3 finished in {(time.time()-t0)/60:.1f} min', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 8: Stage 4 — 6-Tool FSM Eval, 12-Prompt Showcase & BSCT Exports (q4_0 / headq8 / mixed)\n"
                "import os, sys, time\n"
                "os.chdir(REPO_DIR)\n"
                "t0 = time.time()\n"
                "run_live([\n"
                "    sys.executable, '-u', '-m', 'training.v2_1.train_v2_1',\n"
                "    '--stage', '4', '--work-dir', WORK_DIR, '--data-dir', DATA_DIR,\n"
                "    '--export-profiles', 'q4_0,headq8,mixed',\n"
                "])\n"
                "print(f'Stage 4 finished in {(time.time()-t0)/60:.1f} min', flush=True)"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(
                "# Cell 9: Package biscuit_v2_1_release.tar.gz, print md5sums & download\n"
                "import hashlib, os, shutil, tarfile\n\n"
                "def md5_of(path):\n"
                "    h = hashlib.md5()\n"
                "    with open(path, 'rb') as fh:\n"
                "        for chunk in iter(lambda: fh.read(1 << 20), b''):\n"
                "            h.update(chunk)\n"
                "    return h.hexdigest()\n\n"
                "items = [\n"
                "    ('biscuit-qwen3-474m-v2_1-q4_0.bsct', os.path.join(WORK_DIR, 'biscuit-qwen3-474m-v2_1-q4_0.bsct'), True),\n"
                "    ('biscuit-qwen3-474m-v2_1-headq8.bsct', os.path.join(WORK_DIR, 'biscuit-qwen3-474m-v2_1-headq8.bsct'), True),\n"
                "    ('biscuit-qwen3-474m-v2_1-mixed.bsct', os.path.join(WORK_DIR, 'biscuit-qwen3-474m-v2_1-mixed.bsct'), True),\n"
                "    ('ablation_results_v2_1.json', os.path.join(WORK_DIR, 'ablation_results_v2_1.json'), True),\n"
                "    ('ablation_report_v2_1.md', os.path.join(WORK_DIR, 'ablation_report_v2_1.md'), True),\n"
                "    ('parity_ref_v2_1.json', os.path.join(WORK_DIR, 'parity_ref_v2_1.json'), True),\n"
                "    ('live_showcase_v2_1.json', os.path.join(WORK_DIR, 'live_showcase_v2_1.json'), False),\n"
                "    ('stage3_promotion.json', os.path.join(WORK_DIR, 'stage3_promotion.json'), False),\n"
                "    ('dataset_stats_v2_1.json', os.path.join(DATA_DIR, 'dataset_stats_v2_1.json'), True),\n"
                "]\n\n"
                "tar_path = os.path.join(WORK_DIR, 'biscuit_v2_1_release.tar.gz')\n"
                "with tarfile.open(tar_path, 'w:gz') as tf:\n"
                "    for arc, fp, req in items:\n"
                "        if not os.path.exists(fp):\n"
                "            if req:\n"
                "                raise FileNotFoundError(fp)\n"
                "            continue\n"
                "        sz = os.path.getsize(fp)\n"
                "        print(f'  {arc:38s} {sz:12d} B ({sz/(1024*1024):6.2f} MiB) md5={md5_of(fp)}', flush=True)\n"
                "        tf.add(fp, arcname=arc)\n\n"
                "final_tar = '/content/biscuit_v2_1_release.tar.gz'\n"
                "shutil.copy2(tar_path, final_tar)\n"
                "print(f'\\nARCHIVE: {final_tar} ({os.path.getsize(final_tar)/(1024*1024):.2f} MiB) md5={md5_of(final_tar)}', flush=True)\n"
                "try:\n"
                "    from google.colab import files\n"
                "    files.download(final_tar)\n"
                "except Exception as exc:\n"
                "    print(f'Download manually from {final_tar} ({exc})', flush=True)"
            ),
        },
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": cells,
    }
    OUT_NOTEBOOK.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_NOTEBOOK} ({OUT_NOTEBOOK.stat().st_size / 1024:.1f} KiB; bundle {raw_bytes / 1024:.1f} KiB)")
    return OUT_NOTEBOOK


if __name__ == "__main__":
    build_notebook()
