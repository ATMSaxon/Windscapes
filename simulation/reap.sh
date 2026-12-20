#!/bin/bash
# reap.sh <case list>: release cases still claimed by a job that died, so the next
# worker run picks them up. Run only while no production job is running. Prints the
# cases that failed three attempts.
while read -r d; do
  [ -f "$d/done" ] && continue
  [ -d "$d/claim" ] && { rm -rf "$d/claim"; echo "released $d"; }
  n=$(ls -d "$d"/attempts/* 2>/dev/null | wc -l)
  [ "$n" -ge 3 ] && echo "failed 3 times: $d"
done < "$1"
