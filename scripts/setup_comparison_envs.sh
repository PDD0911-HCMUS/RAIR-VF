#!/usr/bin/env bash
set -euo pipefail

action="${1:---plan}"
root="${RAIR_COMPARISON_ENV_ROOT:-/opt/rair-comparison}"
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$action" != "--install" ]]; then
    printf 'Plan only. Separate ChatIR and ImageScope environments will be created under %s.\n' "$root"
    printf 'Run inside the existing Ginger container: bash scripts/setup_comparison_envs.sh --install\n'
    printf 'This installs GPU software in the container, not on SSH/DNS or the host. Allow at least 20 GiB free.\n'
    exit 0
fi
if [[ ! -f /.dockerenv ]]; then
    printf 'Refusing host installation. Run inside the project Docker container on Ginger.\n' >&2
    exit 1
fi
if [[ "$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')" != "3.10" ]]; then
    printf 'The ImageScope CUDA 11.8 wheel below requires Python 3.10.\n' >&2
    exit 1
fi
if [[ -e "$root/chatir" || -e "$root/imagescope" ]]; then
    printf 'Environment directories already exist; do not overwrite them. Choose a new RAIR_COMPARISON_ENV_ROOT.\n' >&2
    exit 1
fi
free_kib="$(df -Pk /opt | awk 'NR==2 {print $4}')"
if (( free_kib < 20 * 1024 * 1024 )); then
    printf 'Insufficient free container storage for isolated GPU stacks; no installation started.\n' >&2
    exit 1
fi
python3 "$project/scripts/prepare_baseline_sources.py"
python3 -m venv "$root/chatir"
"$root/chatir/bin/python" -m pip install --upgrade pip
"$root/chatir/bin/python" -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
"$root/chatir/bin/python" -m pip install transformers==4.26.1 timm==0.4.12 fairscale==0.4.13 numpy==1.26.4 pillow==10.4.0 tqdm==4.66.5

python3 -m venv "$root/imagescope"
"$root/imagescope/bin/python" -m pip install --upgrade pip
"$root/imagescope/bin/python" -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
"$root/imagescope/bin/python" -m pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu118
"$root/imagescope/bin/python" -m pip install https://github.com/vllm-project/vllm/releases/download/v0.5.4/vllm-0.5.4+cu118-cp310-cp310-manylinux1_x86_64.whl
"$root/imagescope/bin/python" -m pip install -r "$project/external/ImageScope/requirements.txt"
printf 'Environment setup finished. No checkpoint downloaded and no experiment run.\n'
