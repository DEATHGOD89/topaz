#!/usr/bin/env bash
# install_models.sh - Download the Real-ESRGAN weights into ./models/.
#
# Required weights:
#   * RealESRGAN_x4plus.pth          (general photo / video, 4x, ~67 MB)
#   * RealESRGAN_x4plus_anime_6B.pth (anime / illustration, 4x, ~17 MB)
#
# Optional weights:
#   * GFPGANv1.4.pth                 (face restoration, ~348 MB)
#
# Usage:
#   ./install_models.sh              # download required + anime
#   ./install_models.sh --gfpgan     # also download GFPGAN
#   ./install_models.sh --force      # re-download even if present

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/models"
mkdir -p "$MODELS_DIR"

GENERAL_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
ANIME_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
GFPGAN_URL="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"

download() {
    local url="$1"
    local dest="$2"
    local force="${3:-no}"

    if [[ -f "$dest" && "$force" != "yes" ]]; then
        echo "[skip] $dest already exists"
        return
    fi

    echo "[get ] $url"
    if command -v curl >/dev/null 2>&1; then
        curl -L --fail --progress-bar -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget --show-progress -q -O "$dest" "$url"
    else
        echo "ERROR: neither curl nor wget is installed." >&2
        exit 1
    fi

    echo "[done] $(basename "$dest") ($(du -h "$dest" | cut -f1))"
}

INCLUDE_GFPGAN="no"
FORCE="no"
for arg in "$@"; do
    case "$arg" in
        --gfpgan) INCLUDE_GFPGAN="yes" ;;
        --force)  FORCE="yes" ;;
        -h|--help)
            echo "Usage: $0 [--gfpgan] [--force]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

echo "Downloading Real-ESRGAN weights into $MODELS_DIR ..."

download "$GENERAL_URL" "$MODELS_DIR/RealESRGAN_x4plus.pth"          "$FORCE"
download "$ANIME_URL"   "$MODELS_DIR/RealESRGAN_x4plus_anime_6B.pth"  "$FORCE"

if [[ "$INCLUDE_GFPGAN" == "yes" ]]; then
    download "$GFPGAN_URL" "$MODELS_DIR/GFPGANv1.4.pth" "$FORCE"
fi

echo
echo "Models in $MODELS_DIR:"
ls -lh "$MODELS_DIR"/*.pth 2>/dev/null || true