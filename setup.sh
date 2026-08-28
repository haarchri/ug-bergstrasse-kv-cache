#!/bin/bash
# setup.sh — nanoschnack venv setup

set -e

# ── Python 3.12 finden ─────────────────────────────────────────────────────
PYTHON=""
for cmd in python3.12 python3 python; do
  if command -v "$cmd" &>/dev/null; then
    VER=$("$cmd" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null)
    if [[ "$VER" == "3.12" ]]; then
      PYTHON="$cmd"
      break
    fi
  fi
done

if [[ -z "$PYTHON" ]]; then
  echo "Python 3.12 nicht gefunden."
  echo ""
  echo "   Installiere mit Homebrew:"
  echo "   brew install python@3.12"
  echo ""
  echo "   Oder mit pyenv:"
  echo "   pyenv install 3.12"
  echo "   pyenv local 3.12"
  echo ""
  # Fallback: nimm was da ist
  PYTHON="python3"
  echo "   Versuche mit $(python3 --version) weiterzumachen..."
  echo ""
fi

echo "→ Python: $($PYTHON --version)"

# ── venv erstellen ─────────────────────────────────────────────────────────
if [ ! -d "venv" ]; then
  echo "→ Erstelle venv..."
  $PYTHON -m venv venv
  echo "  ✓ venv erstellt"
else
  echo "→ venv existiert bereits ✓"
fi

# ── pip upgraden ───────────────────────────────────────────────────────────
echo "→ Upgrading pip..."
./venv/bin/pip install --upgrade pip --quiet

# ── Dependencies installieren ──────────────────────────────────────────────
echo "→ Installiere Dependencies..."

./venv/bin/pip install \
  "torch>=2.0.0" \
  "numpy>=1.24.0" \
  "tokenizers>=0.22.1" \
  "datasets>=2.0.0" \
  --quiet

echo "  ✓ Alles installiert"
echo ""

# ── Kurzer Test ─────────────────────────────────────────────────────────────
echo "→ Teste Installation..."
./venv/bin/python -c "
import torch
print(f'  torch:      {torch.__version__}')
print(f'  device:     {\"mps\" if torch.backends.mps.is_available() else \"cpu\"}')
import numpy; print(f'  numpy:      {numpy.__version__}')
import tokenizers; print(f'  tokenizers: {tokenizers.__version__}')
print()
print('  ✓ Alles OK')
"
