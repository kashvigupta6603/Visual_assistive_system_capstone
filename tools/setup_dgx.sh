#!/bin/bash
# ============================================================================
# DGX environment setup script -- run this once per fresh session/kernel.
# Safe to re-run any time; every step checks before applying so nothing
# breaks if it's already been done.
#
# Usage:
#   bash setup.sh
# ============================================================================

set -u  # error on unset vars, but do NOT use -e -- we want to continue past
        # individual step failures and report them at the end instead of
        # aborting the whole script on the first hiccup.

PROJECT_DIR="/workspace/visual_assistive-system"
CONSTRAINTS="/root/constraints.txt"
FAILURES=()

step() {
    echo ""
    echo "=== $1 ==="
}

check_fail() {
    if [ $? -ne 0 ]; then
        FAILURES+=("$1")
        echo "!!! FAILED: $1"
    fi
}

# ----------------------------------------------------------------------------
step "1. Ensure constraints file exists (numpy + opencv version pins)"
# ----------------------------------------------------------------------------
if [ ! -f "$CONSTRAINTS" ]; then
    cat > "$CONSTRAINTS" << 'EOF'
numpy==1.26.4
opencv-contrib-python-headless==4.8.1.78
opencv-python-headless==4.8.1.78
opencv-contrib-python==4.8.1.78
opencv-python==4.8.1.78
EOF
    echo "Created $CONSTRAINTS"
else
    echo "Already exists: $CONSTRAINTS"
fi

# ----------------------------------------------------------------------------
step "2. Verify OpenCV is a clean, single, correct-version install with data files -- purge and reinstall if not"
# ----------------------------------------------------------------------------
OPENCV_PIN="4.8.1.78"
DIST_PACKAGES="/usr/local/lib/python3.10/dist-packages"

opencv_is_healthy() {
    # Returns success (0) only if: import works, version matches our pin,
    # AND the haarcascade data file actually exists on disk. Any single
    # failure here means something is inconsistent (mixed wheels, a base
    # image's default build, files clobbered by another package) and a
    # full purge+reinstall is safer than trying to patch around it.
    python -c "
import sys
try:
    import cv2, os
    assert cv2.__version__ == '$OPENCV_PIN', f'version mismatch: {cv2.__version__}'
    assert hasattr(cv2, 'data'), 'cv2.data missing'
    cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
    assert os.path.exists(cascade_path), f'cascade file missing: {cascade_path}'
except Exception as e:
    print('UNHEALTHY:', e)
    sys.exit(1)
sys.exit(0)
" 2>/dev/null
}

OPENCV_PKG_COUNT=$(python -m pip list 2>/dev/null | grep -ci "^opencv")

if opencv_is_healthy && [ "$OPENCV_PKG_COUNT" -le 1 ]; then
    echo "OpenCV already healthy: version $OPENCV_PIN, single package, cascade data present."
else
    echo "OpenCV is missing, wrong version, mixed with other wheels, or missing data files -- doing a full clean reinstall."
    # NOTE: 'opencv' (no suffix) is NVIDIA's own custom-compiled build baked
    # into the base container image -- a distinct package identity from the
    # community opencv-python family. It must be explicitly uninstalled too,
    # or its files (which lack the cv2.data Python submodule entirely, since
    # that's a pip-wheel-only convention) keep winning on disk.

    python -m pip uninstall -y opencv opencv-python opencv-python-headless \
        opencv-contrib-python opencv-contrib-python-headless > /dev/null 2>&1

    rm -rf "$DIST_PACKAGES/cv2"
    rm -rf "$DIST_PACKAGES/cv2.libs"
    rm -rf "$DIST_PACKAGES"/opencv*dist-info
    rm -rf "$DIST_PACKAGES"/opencv*egg-info

    python -m pip install --no-cache-dir --no-deps "opencv-contrib-python-headless==$OPENCV_PIN"

    if opencv_is_healthy; then
        echo "Clean reinstall succeeded: OpenCV $OPENCV_PIN with cascade data confirmed present."
    else
        echo "!!! OpenCV still unhealthy after clean reinstall -- needs manual investigation."
        FAILURES+=("opencv clean reinstall")
    fi
fi

# ----------------------------------------------------------------------------
step "3. Fake dist-info metadata for opencv variants (prevents pip from re-installing conflicting builds)"
# ----------------------------------------------------------------------------
for pkg in opencv_python opencv_contrib_python opencv_python_headless; do
    dir="$DIST_PACKAGES/${pkg}-${OPENCV_PIN}.dist-info"
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        printf "Metadata-Version: 2.1\nName: %s\nVersion: %s\n" "${pkg//_/-}" "$OPENCV_PIN" > "$dir/METADATA"
        echo "${pkg}-${OPENCV_PIN}.dist-info/METADATA,," > "$dir/RECORD"
        touch "$dir/INSTALLER"
        echo "Created fake metadata: $pkg"
    else
        echo "Already exists: $pkg fake metadata"
    fi
done

# ----------------------------------------------------------------------------
step "4. Confirm real cv2 is installed and working"
# ----------------------------------------------------------------------------
python -c "import cv2; print('cv2:', cv2.__version__, cv2.__file__)"
check_fail "cv2 import"

# ----------------------------------------------------------------------------
step "5. Patch torch version string (sitecustomize.py) so transformers detects it"
# ----------------------------------------------------------------------------
SITECUSTOMIZE="/etc/python3.10/sitecustomize.py"
if ! grep -q "a0.*in torch.__version__" "$SITECUSTOMIZE" 2>/dev/null; then
    cat >> "$SITECUSTOMIZE" << 'EOF'

import torch
if "a0" in torch.__version__:
    torch.__version__ = torch.__version__.split("a0")[0]
EOF
    echo "Patched $SITECUSTOMIZE"
else
    echo "Already patched: $SITECUSTOMIZE"
fi

# ----------------------------------------------------------------------------
step "6. Patch torch's own package metadata (Version: field) to match"
# ----------------------------------------------------------------------------
TORCH_DIST_INFO=$(find /usr/local/lib/python3.10/dist-packages -maxdepth 1 -iname "torch-*.dist-info" | head -1)
if [ -n "$TORCH_DIST_INFO" ]; then
    CURRENT_VERSION=$(grep "^Version:" "$TORCH_DIST_INFO/METADATA" | head -1)
    if [[ "$CURRENT_VERSION" == *"a0"* ]]; then
        sed -i 's/^Version: .*/Version: 2.4.0/' "$TORCH_DIST_INFO/METADATA"
        echo "Patched torch METADATA version to 2.4.0"
    else
        echo "torch METADATA already clean: $CURRENT_VERSION"
    fi
else
    echo "!!! Could not find torch dist-info folder -- skipping"
fi

# ----------------------------------------------------------------------------
step "7. Verify torch + transformers see each other correctly"
# ----------------------------------------------------------------------------
python -c "
import torch, transformers
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('transformers:', transformers.__version__)
print('torch backend available:', transformers.utils.is_torch_available())
"
check_fail "torch/transformers verification"

# ----------------------------------------------------------------------------
step "8. Ensure ffmpeg CLI is available (via imageio-ffmpeg, symlinked)"
# ----------------------------------------------------------------------------
if ! command -v ffmpeg &> /dev/null; then
    python -m pip install imageio-ffmpeg -c "$CONSTRAINTS" --no-deps -q
    FFMPEG_BIN=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
    if [ -n "$FFMPEG_BIN" ]; then
        ln -sf "$FFMPEG_BIN" /usr/local/bin/ffmpeg
        chmod +x /usr/local/bin/ffmpeg
        echo "Installed and linked ffmpeg -> $FFMPEG_BIN"
    else
        echo "!!! Could not locate imageio_ffmpeg binary"
    fi
else
    echo "Already available: $(which ffmpeg)"
fi
ffmpeg -version > /dev/null 2>&1
check_fail "ffmpeg availability"

# ----------------------------------------------------------------------------
step "9. Ensure funasr's dependency chain is installed"
# ----------------------------------------------------------------------------
declare -A DEPS=(
    [omegaconf]="omegaconf"
    [antlr4]="antlr4-python3-runtime==4.9.3"
    [kaldiio]="kaldiio"
    [hydra]="hydra-core"
    [soundfile]="soundfile"
    [srt]="srt"
    [vosk]="vosk"
)
for import_name in "${!DEPS[@]}"; do
    pip_pkg="${DEPS[$import_name]}"
    if ! python -c "import $import_name" 2>/dev/null; then
        echo "Installing $pip_pkg ..."
        python -m pip install "$pip_pkg" -c "$CONSTRAINTS" --no-deps -q
    else
        echo "Already installed: $import_name"
    fi
done

# ----------------------------------------------------------------------------
step "10. Ensure torchaudio + torio (pure-Python source copies) are in place"
# ----------------------------------------------------------------------------
TORCHAUDIO_DEST="/usr/local/lib/python3.10/dist-packages/torchaudio"
TORCHAUDIO_SRC="/workspace/torchaudio-src/src/torchaudio"
TORIO_DEST="/usr/local/lib/python3.10/dist-packages/torio"
TORIO_SRC="/workspace/torchaudio-src/src/torio"

# torchaudio's _backend/utils.py imports directly from torio (FFmpeg-based
# streaming I/O, split into its own package in newer torchaudio versions),
# so both must be present together or the import chain breaks partway
# through even if torchaudio itself copied over fine.
if ! python -c "import torchaudio; import torio" 2>/dev/null; then
    if [ -d "$TORCHAUDIO_SRC" ] && [ -d "$TORIO_SRC" ]; then
        rm -rf "$TORCHAUDIO_DEST"
        cp -r "$TORCHAUDIO_SRC" "$TORCHAUDIO_DEST"
        rm -rf "$TORIO_DEST"
        cp -r "$TORIO_SRC" "$TORIO_DEST"
        echo "Copied torchaudio + torio pure-Python source into dist-packages"
    else
        echo "!!! $TORCHAUDIO_SRC or $TORIO_SRC not found -- cannot restore torchaudio/torio."
        echo "    Re-clone with: git clone --branch v2.4.0 --depth 1 https://github.com/pytorch/audio.git /workspace/torchaudio-src"
    fi
else
    echo "torchaudio + torio already importable"
fi
python -c "import torchaudio, torio; print('torchaudio:', torchaudio.__version__)" 2>&1
check_fail "torchaudio/torio import"

# ----------------------------------------------------------------------------
step "11. Verify funasr imports cleanly end to end"
# ----------------------------------------------------------------------------
python -c "from funasr import AutoModel; print('funasr import OK')" 2>&1
check_fail "funasr import"

# ----------------------------------------------------------------------------
step "12. Final full-stack verification"
# ----------------------------------------------------------------------------
python -c "
import cv2, numpy, torch, transformers
print('cv2:', cv2.__version__)
print('numpy:', numpy.__version__)
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('transformers:', transformers.__version__)
import ultralytics; print('ultralytics:', ultralytics.__version__)
import mediapipe as mp; print('mediapipe:', mp.__version__)
import easyocr; print('easyocr OK')
from faster_whisper import WhisperModel; print('faster-whisper OK')
"
check_fail "final full-stack verification"

# ----------------------------------------------------------------------------
echo ""
echo "============================================================"
if [ ${#FAILURES[@]} -eq 0 ]; then
    echo "ALL CHECKS PASSED. Environment is ready."
    echo "Next: cd $PROJECT_DIR && python -m src.main"
else
    echo "COMPLETED WITH ${#FAILURES[@]} FAILURE(S):"
    for f in "${FAILURES[@]}"; do
        echo "  - $f"
    done
    echo "Review the output above for the specific error on each."
fi
echo "============================================================"