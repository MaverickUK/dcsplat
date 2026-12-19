#!/bin/bash
# Burn build/dcsplat.iso (from `make disc`) to a blank CD-R as a self-booting
# Dreamcast MIL-CD, with cdrecord (Homebrew: brew install cdrtools).
#
#   tools/burn_disc.sh            burn at 4x (raised to the disc's minimum if
#                                 it is rated higher), on the first CD writer
#   SPEED=8 tools/burn_disc.sh    choose the speed yourself
#
# Slow burns read most reliably on a Dreamcast's GD-ROM laser; 4x is the usual
# advice. But media built for high speeds can burn worse below their rated
# range, so the script reads the blank disc's rated speeds (ATIP) first.
#
# Standard two-session layout: session 1 is a short silent audio track,
# session 2 the data track (with the IP.BIN boot sector) starting at
# LBA 11702, which is where mkdcdisc built the ISO to sit.
set -euo pipefail
cd "$(dirname "$0")/.."
# Run with sudo on macOS (cdrecord needs root to open the drive); sudo's
# PATH leaves out Homebrew, so add it back.
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

ISO=build/dcsplat.iso
SPEED=${SPEED:-}
EXPECT_MSINFO="0,11702"

[ -f "$ISO" ] || { echo "No $ISO: run 'make disc' first." >&2; exit 1; }
command -v cdrecord >/dev/null || { echo "cdrecord not found: brew install cdrtools" >&2; exit 1; }

# Once a disc has a session, macOS mounts it (as an Audio CD) and holds the
# drive; release it so cdrecord can open the writer.
CDDISK=$(drutil status 2>/dev/null | sed -n 's/.*Name: *\(\/dev\/disk[0-9]*\).*/\1/p' | head -1)
if [ -n "$CDDISK" ]; then
    diskutil unmountDisk "$CDDISK" >/dev/null 2>&1 || true
fi

# On macOS cdrecord talks to CD writers through IOKit: IOCompactDiscServices
# for drives macOS supports, IODVDServices for DVD writers it lists as
# "Unsupported" (such as the LG GP60NS60).
if [ -z "${DEV:-}" ]; then
    for d in IOCompactDiscServices IODVDServices; do
        if cdrecord dev="$d" -inq >/dev/null 2>&1; then DEV=$d; break; fi
    done
fi
[ -n "${DEV:-}" ] || { echo "No CD writer answered (run with sudo; is the drive plugged in?)" >&2; exit 1; }
echo "Using writer: $DEV"
cdrecord dev="$DEV" -inq

# Resume: a disc that already has the audio session, with the next session
# at the right place, only needs the data track.
HAVE=$(cdrecord dev="$DEV" -msinfo 2>/dev/null || true)
RESUME=0
if [ "$HAVE" = "$EXPECT_MSINFO" ]; then
    RESUME=1
    echo "This disc already has session 1 (next session at $HAVE): writing only the data track."
fi

# The blank disc's rated write speeds, from its ATIP
ATIP=$(cdrecord dev="$DEV" -atip 2>&1 || true)
echo "$ATIP" | grep -iE "manufacturer|speed|disk type|lead-out" || true
MIN_SPEED=$(echo "$ATIP" | sed -n 's/.*[Ll]owest recommended speed[^0-9]*\([0-9]*\).*/\1/p' | head -1)
if [ -z "$SPEED" ]; then
    SPEED=4
    if [ -n "$MIN_SPEED" ] && [ "$MIN_SPEED" -gt "$SPEED" ]; then
        SPEED=$MIN_SPEED
        echo "This disc is rated for ${MIN_SPEED}x and up, so burning at ${SPEED}x."
    fi
fi

echo
if [ "$RESUME" = 1 ]; then
    echo "This writes the data track of $ISO to the disc in the drive. Ctrl-C now to stop."
else
    echo "This writes $ISO to the blank CD-R in the drive (two sessions). Ctrl-C now to stop."
fi
read -r -p "Press Return to burn at ${SPEED}x... "

# macOS: the disk arbitration daemon keeps claiming the disc between
# commands, which stops cdrecord getting exclusive access. The standard fix:
# eject, pause the daemon, reinsert, burn, and always resume it afterwards
# (no new disks mount while it is paused).
DA_PID=$(pgrep -x diskarbitrationd || true)
resume_da() {
    if [ -n "$DA_PID" ]; then
        kill -CONT "$DA_PID" 2>/dev/null || true
        echo "Disk arbitration resumed."
    fi
}
if [ -n "$DA_PID" ]; then
    trap resume_da EXIT INT TERM
    [ -n "$CDDISK" ] && diskutil unmountDisk "$CDDISK" >/dev/null 2>&1 || true
    drutil eject >/dev/null 2>&1 || true
    kill -STOP "$DA_PID"
    echo
    echo "Disk arbitration paused (it is resumed automatically when this script ends)."
    read -r -p "Push the drive tray closed with the disc in it, wait 10 seconds, then press Return... "
    for i in 1 2 3 4 5 6 7 8 9 10; do                 # wait for the disc to be ready
        cdrecord dev="$DEV" -msinfo >/dev/null 2>&1 && break
        sleep 2
    done
fi

# Track-at-once for both sessions: some drives (e.g. the LG GP60NS60) reject
# the cue sheet that session-at-once needs for the data track.
if [ "$RESUME" = 0 ]; then
    mkdir -p build
    dd if=/dev/zero bs=2352 count=300 of=build/audio.raw 2>/dev/null   # 4 s of silence
    echo "Session 1: audio track"
    cdrecord dev="$DEV" -v speed="$SPEED" -tao -multi -audio build/audio.raw
fi

MSINFO=$(cdrecord dev="$DEV" -msinfo)
echo "Next session starts at: $MSINFO"
if [ "$MSINFO" != "$EXPECT_MSINFO" ]; then
    echo "Expected $EXPECT_MSINFO. The data track would land in the wrong place;" >&2
    echo "stopping before session 2 (this disc is spoiled, sorry)." >&2
    exit 1
fi

echo "Session 2: data track"
cdrecord dev="$DEV" -v speed="$SPEED" -tao -eject -xa "$ISO"
echo "Done. Put the disc in the Dreamcast."
