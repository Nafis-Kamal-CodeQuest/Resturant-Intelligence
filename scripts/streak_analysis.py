"""Parse verbose run_video output and report presence streaks per zone."""
import re

lines = open('data/out/verbose.txt', encoding='utf-16-le').readlines()

sample_re = re.compile(r'\[\s*([\d.]+)s\] people=\s*\d+\s+per table: (.+)')
event_re  = re.compile(r'\[\s*([\d.]+)s\]\s+(\w+)\s+table_seated')

tables = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
samples = []
seated_times = {}

for line in lines:
    m = sample_re.search(line)
    if m:
        t = float(m.group(1))
        counts = eval(m.group(2))
        samples.append((t, counts))
    m = event_re.search(line)
    if m:
        seated_times[m.group(2)] = float(m.group(1))

SEAT_S = 10.0

print('--- Presence streaks per zone (seat_confirm_s=10) ---\n')
for tbl in tables:
    streak_start = None
    streak_prev  = None
    streaks = []  # list of (start, end, duration)

    for t, counts in samples:
        present = counts.get(tbl, 0) > 0
        if present:
            if streak_start is None:
                streak_start = t
            streak_prev = t
        else:
            if streak_start is not None:
                streaks.append((streak_start, streak_prev, streak_prev - streak_start))
                streak_start = None
                streak_prev  = None
    if streak_start is not None:
        streaks.append((streak_start, streak_prev, streak_prev - streak_start))

    seated_t = seated_times.get(tbl)
    print(f'{tbl}  (seated event at {seated_t}s):')

    if not streaks:
        print('  no presence detected')
        print()
        continue

    seating_streak_found = False
    non_seating = []

    for s, e, dur in streaks:
        # A streak ends in a seat event if the seat event fired during or just after it,
        # and the streak was long enough to satisfy the timer (>= SEAT_S).
        is_seating = (
            seated_t is not None
            and dur >= SEAT_S - 0.5          # allow half a sample interval slop
            and s <= seated_t <= e + SEAT_S  # event fired within plausible window
        )
        tag = '  -> SEATED' if is_seating else ''
        print(f'  {s:.1f}s – {e:.1f}s  dur={dur:.1f}s{tag}')
        if is_seating:
            seating_streak_found = True
        else:
            non_seating.append((s, e, dur))

    if non_seating:
        longest = max(non_seating, key=lambda x: x[2])
        margin  = SEAT_S - longest[2]
        print(f'  longest non-seating streak: {longest[0]:.1f}s – {longest[1]:.1f}s  '
              f'dur={longest[2]:.1f}s  margin below 10s = {margin:.1f}s')
    else:
        print('  every streak led to seating or none were long enough to record separately')
    print()
