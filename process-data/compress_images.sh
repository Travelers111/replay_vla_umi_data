#!/bin/bash
# Run compress_images_accel.py against /media/midea/eai-16/ftumi_data. Logs full
# output to a timestamped file alongside this script. Extra args after the data
# directory are forwarded to the Python script (e.g. --quality, --file-workers,
# --encode-threads).

set -euo pipefail

DATA_DIR="${1:-/media/jqh/eai-16/ftumi_data}"
shift || true
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$SCRIPT_DIR/logs/compress_images_$(date +%Y%m%d_%H%M%S).log"

if [ ! -d "$DATA_DIR" ]; then
    echo "Error: directory not found: $DATA_DIR" >&2
    exit 1
fi

cd "$SCRIPT_DIR"

echo "Checking data integrity under: $DATA_DIR"
python -u check_data.py --data-dir "$DATA_DIR"
echo

echo "Compressing collection_*.hdf5 under: $DATA_DIR"
echo "Log file: $LOG_FILE"
echo

python -u compress_images_accel.py --data-dir "$DATA_DIR" "$@" 2>&1 | tee "$LOG_FILE"
