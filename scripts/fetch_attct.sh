#!/usr/bin/env bash
# AttCT (jailbreak wrapper templates) has no license, so it is fetched, not vendored. Pinned commit.
source "$(dirname "$0")/common.sh"
DEST=${RETOK_ATTCT:-third_party/AttCT}
[ -d "$DEST/.git" ] || git clone https://github.com/c-wei/AttCT.git "$DEST"
git -C "$DEST" checkout -q b3c18969343c57dbb040181ff896acff2d0154db
echo "AttCT at $DEST"
