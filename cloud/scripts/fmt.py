"""Formats demo.sh output. Reads JSON on stdin.

  fmt.py week     summary of GET /projections?week=N
  fmt.py spread   one JSON object per line (50 POSTs) -> which pod served how many
"""

import collections
import json
import sys

mode = sys.argv[1]
if mode == "week":
    d = json.load(sys.stdin)
    print(f"  {d['count']} projections saved for {d['season']} week {d['week']} (last 5):")
    for p in d["projections"][-5:]:
        print(
            f"  id {p['id']:>3}  {p['player_name']:<16} rec_yds {p['rec_yds']:>5}  "
            f"rush_yds {p['rush_yds']:>5}  by {p['served_by']}"
        )
elif mode == "spread":
    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    ok = sum("id" in r for r in rows)
    print(f"  {ok}/{len(rows)} succeeded. Served by:")
    counts = collections.Counter(r.get("served_by", "error") for r in rows)
    for pod, n in counts.most_common():
        print(f"    {pod:<32} {n:>3}  " + "#" * n)
