#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/systemd"
DST_DIR="${HOME}/.config/systemd/user"
APPLY=0
START=0
ENABLE=0

for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=1 ;;
    --start) START=1 ;;
    --enable) ENABLE=1 ;;
    -h|--help)
      echo "Usage: $0 [--apply] [--enable] [--start]"
      echo "  Default (no flags): dry-run showing files to install into ${DST_DIR}."
      echo "  --apply:  copy units + media-stack.env to ${DST_DIR} and run systemctl --user daemon-reload."
      echo "  --enable: after --apply, enable daily default hardpro-media-stack.target (keep heavy profiles off boot)."
      echo "  --start:  after --apply, run check_gpu_guard.py and start daily hardpro-media-stack.target."
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      exit 2
      ;;
  esac
done

FILES=(
  "media-stack.env"
  "check_gpu_guard.py"
  "hardpro-media-tela.service"
  "hardpro-media-tela-full.service"
  "hardpro-media-edserver.service"
  "hardpro-media-upscaler.service"
  "hardpro-media-comfyui.service"
  "hardpro-media-router.service"
  "hardpro-media-stack.target"
)

if [[ "$APPLY" -eq 0 ]]; then
  echo "[dry-run] Would install into ${DST_DIR}:"
  for f in "${FILES[@]}"; do
    echo "  ${SRC_DIR}/${f} -> ${DST_DIR}/${f}"
  done
  echo "[dry-run] Re-run with --apply to install (and optionally --start after verifying GPU is free)."
  exit 0
fi

mkdir -p "${DST_DIR}"
for f in "${FILES[@]}"; do
  install -m 0644 "${SRC_DIR}/${f}" "${DST_DIR}/${f}"
done
chmod 0755 "${DST_DIR}/check_gpu_guard.py" "${SRC_DIR}/check_gpu_guard.py"

systemctl --user daemon-reload
echo "Installed units into ${DST_DIR} and reloaded systemd user daemon."

if [[ "$ENABLE" -eq 1 ]]; then
  systemctl --user disable hardpro-media-tela-full.service hardpro-media-comfyui.service 2>/dev/null || true
  systemctl --user enable hardpro-media-stack.target
  echo "Enabled daily default hardpro-media-stack.target on boot (heavy profiles remain on-demand)."
fi

if [[ "$START" -eq 1 ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${DST_DIR}/media-stack.env"
  set +a
  /usr/bin/python3 "${SRC_DIR}/check_gpu_guard.py"
  systemctl --user start hardpro-media-stack.target
  systemctl --user status hardpro-media-stack.target --no-pager
fi
