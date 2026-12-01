#!/bin/sh
# Runs one heavy program and stops it if it takes too much memory, so a render can never bring the Mac down.
#   sh guard.sh <most GB> <log file> <program> [its arguments...]
# Every second it reads the program's real memory (what Activity Monitor shows: this counts memory the Mac has
# squeezed or moved to disk, which the usual "rss" figure leaves out), and the share of the Mac's memory still free.
# It stops the program when it passes <most GB>, or when less than 12% of the Mac's memory is free.
# Prints a line every 10 seconds, and the highest figure at the end. Exit code 9 = stopped for memory.
CAP_MB=$(($1 * 1024)); LOG=$2; shift 2
"$@" >> "$LOG" 2>&1 &
B=$!
PEAK=0; N=0; WHY=
while kill -0 $B 2>/dev/null; do
  M=$(footprint -p $B 2>/dev/null | awk '/phys_footprint:/ { v = $2; if ($3 == "GB") v *= 1024; else if ($3 == "KB") v /= 1024; printf "%d", v; exit }')
  M=${M:-0}; [ "$M" -gt "$PEAK" ] && PEAK=$M
  FREE=$(sysctl -n kern.memorystatus_level 2>/dev/null); FREE=${FREE:-100}
  [ $((N % 10)) -eq 0 ] && echo "$N s: $M MB, Mac free $FREE%"
  if [ "$M" -gt "$CAP_MB" ]; then WHY="passed $((CAP_MB / 1024)) GB ($M MB)"; fi
  if [ "$FREE" -lt "${MIN_FREE:-12}" ]; then WHY="the Mac had $FREE% of its memory free"; fi
  if [ -n "$WHY" ]; then kill -9 $B; echo "STOPPED: $WHY"; wait $B 2>/dev/null; echo "peak $PEAK MB"; exit 9; fi
  N=$((N + 1)); sleep 1
done
wait $B; CODE=$?
echo "peak $PEAK MB"
exit $CODE
