#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${HOME}/.config/systemd/user/media-stack.env"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUARD="${SCRIPT_DIR}/systemd/check_gpu_guard.py"
PROFILE="${1:-status}"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing ${ENV_FILE}; run ./deploy/install_systemd.sh --apply first." >&2
  exit 1
fi

case "${PROFILE}" in
  status)
    systemctl --user list-units 'hardpro-media-*' --no-pager
    exit 0
    ;;
  daily|tela-full|comfy)
    ;;
  *)
    echo "Usage: $0 <daily|tela-full|comfy|status>" >&2
    exit 2
    ;;
esac

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a
/usr/bin/python3 "${GUARD}"

case "${PROFILE}" in
  daily)
    systemctl --user stop hardpro-media-tela-full.service hardpro-media-comfyui.service 2>/dev/null || true
    systemctl --user start hardpro-media-stack.target
    ;;
  tela-full)
    systemctl --user stop hardpro-media-tela.service hardpro-media-edserver.service hardpro-media-upscaler.service hardpro-media-comfyui.service 2>/dev/null || true
    systemctl --user start hardpro-media-tela-full.service hardpro-media-router.service
    ;;
  comfy)
    systemctl --user stop hardpro-media-tela.service hardpro-media-tela-full.service hardpro-media-edserver.service hardpro-media-upscaler.service 2>/dev/null || true
    systemctl --user start hardpro-media-comfyui.service hardpro-media-router.service
    ;;
esac

systemctl --user list-units 'hardpro-media-*' --no-pager
