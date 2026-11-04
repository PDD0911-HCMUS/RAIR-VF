#!/usr/bin/env bash
set -euo pipefail

SRC="${RAIR_LOCAL_REPO:-/home/duypd/ThisPC-DuyPC/RAGInteractIR}"
DST="${RAIR_RADISH_REPO:-/radish/phamd/duypd-proj/RAGInteractIR}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FILTER_FILE="$SCRIPT_DIR/sync_to_radish.rsync-filter"

if [ ! -d "$SRC" ]; then
  echo "Source directory does not exist: $SRC" >&2
  exit 1
fi

if [ ! -f "$FILTER_FILE" ]; then
  echo "Sync filter does not exist: $FILTER_FILE" >&2
  exit 1
fi

# .gitignore does not affect rsync. Preserve server data/env by using explicit filters.
# Extra arguments such as --dry-run --itemize-changes are passed to rsync.
sync_tree() {
  local source_dir="$1"
  local destination_dir="$2"
  shift 2
  mkdir -p "$destination_dir"
  rsync -rv --inplace --no-times --no-perms --no-owner --no-group --omit-dir-times \
    --filter="merge $FILTER_FILE" \
    "$@" \
    "$source_dir/" "$destination_dir/"
}

sync_tree "$SRC" "$DST" "$@"

# Copy metadata through an explicit subdirectory, even when its parent is a symlink.
for dataset_name in VisDial Flickr; do
  protocol_source="$SRC/datasets/$dataset_name/protocol_v2"
  if [ -d "$protocol_source" ]; then
    sync_tree "$protocol_source" "$DST/datasets/$dataset_name/protocol_v2" "$@"
  fi
done

echo "Source/config rsync completed (datasets and run artifacts excluded):"
echo "  $SRC -> $DST"
