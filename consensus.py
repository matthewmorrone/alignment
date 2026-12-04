# Builds the line-start reference set by consensus of independent aligners: Whisper large-v3 via
# stable-ts (W1 = the VAD-on iCloud SRTs, W0 = VAD-off regenerations in oracles-vad0/ when present),
# the Japanese wav2vec2 CTC pass (X = xlsr/<title>.json) and the MMS fp32 pass (M = mms/<title>.json,
# the app's own model family, so only ever a tie-breaker). A line is CONFIRMED when two votes from
# different families agree within CONFIRM s; its start is the mean of every vote within CONFIRM of
# that pair. Writes consensus/<title>.srt (confirmed lines) + .disputed.txt, prints a per-song table.
import os, re, glob, json, unicodedata, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
ICLOUD = '/Users/matthewmorrone/Library/Mobile Documents/com~apple~CloudDocs/Documents/subtitles'
FIX = '/Users/matthewmorrone/Projects/Kioku/KiokuTests/Fixtures/alignment'
OUT = os.path.join(HERE, 'consensus'); os.makedirs(OUT, exist_ok=True)
CONFIRM = 0.25
FAMILY = {'W1': 'whisper', 'W0': 'whisper', 'X': 'xlsr', 'M': 'mms'}

def norm(s): return re.sub(r'[\s\W_]+', '', unicodedata.normalize('NFKC', s))
def parse_srt(p):
    cues = []
    for block in re.split(r'\n\s*\n', open(p, encoding='utf-8').read().strip()):
        ls = block.strip().split('\n')
        if len(ls) < 3: continue
        m = re.match(r'(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)', ls[1])
        if not m: continue
        g = [int(x) for x in m.groups()]
        cues.append((g[0]*3600+g[1]*60+g[2]+g[3]/1000, g[4]*3600+g[5]*60+g[6]+g[7]/1000, ' '.join(ls[2:])))
    return cues
def srt_starts(lines, p):
    # monotonic text match: each note line takes the next cue whose text equals it
    cues, out, i = parse_srt(p), [], 0
    for line in lines:
        hit = None
        for j in range(i, len(cues)):
            if norm(cues[j][2]) == norm(line): hit, i = cues[j][0], j + 1; break
        out.append(hit)
    return out
def json_starts(p): return [r['start'] for r in json.load(open(p))] if os.path.exists(p) else None
def fmt(s): return f'{int(s//3600):02d}:{int(s%3600//60):02d}:{int(s%60):02d},{int(round((s%1)*1000)):03d}'

def decide(votes):
    # votes: {source: start}; returns (mean start, confirming pair) or (None, None)
    for a, b in itertools.combinations(sorted(votes), 2):
        if FAMILY[a] == FAMILY[b] or abs(votes[a] - votes[b]) > CONFIRM: continue
        mid = (votes[a] + votes[b]) / 2
        agree = [v for v in votes.values() if abs(v - mid) <= CONFIRM]
        return sum(agree) / len(agree), f'{a}+{b}'
    return None, None

rows = []; tot = {}
for jp in sorted(glob.glob(f'{HERE}/xlsr/*.json')):
    title = os.path.basename(jp)[:-5]
    B = json.load(open(jp)); lines = [r['line'] for r in B]; ends = [r['end'] for r in B]
    w1 = f'{ICLOUD}/{title}.srt'
    if not os.path.exists(w1): w1 = f'{FIX}/tsukiiro-chainon.ground-truth.srt' if 'チェイノン' in title else None
    src = {'X': [r['start'] for r in B], 'M': json_starts(f'{HERE}/mms/{title}.json')}
    if w1: src['W1'] = srt_starts(lines, w1)
    if os.path.exists(f'{HERE}/oracles-vad0/{title}.srt'): src['W0'] = srt_starts(lines, f'{HERE}/oracles-vad0/{title}.srt')
    src = {k: v for k, v in src.items() if v}
    srt, disputed, by = [], [], {}
    for i, line in enumerate(lines):
        votes = {k: v[i] for k, v in src.items() if v[i] is not None}
        s, pair = decide(votes)
        if s is None:
            disputed.append(line + '  ' + ' '.join(f'{k}={v:.2f}' for k, v in sorted(votes.items()))); srt.append((0, 0, line)); continue
        by[pair] = by.get(pair, 0) + 1
        srt.append((s, max(ends[i] or 0, s + 0.3), line))
    with open(f'{OUT}/{title}.srt', 'w') as f:
        for i, (s, e, line) in enumerate(srt, 1): f.write(f'{i}\n{fmt(s)} --> {fmt(e)}\n{line}\n\n')
    open(f'{OUT}/{title}.disputed.txt', 'w').write('\n'.join(disputed) + '\n')
    rows.append((title, ''.join(sorted(src)), len(lines), sum(by.values()), by))
    for k, v in by.items(): tot[k] = tot.get(k, 0) + v
    tot['n'] = tot.get('n', 0) + len(lines); tot['c'] = tot.get('c', 0) + sum(by.values())
pairs = sorted(k for k in tot if '+' in k)
print(f'{"song":26s} votes  lines  confirmed  ' + '  '.join(f'{p:>6s}' for p in pairs))
for t, v, n, c, by in rows: print(f'{t:26s} {v:5s}  {n:5d}  {c:5d} {100*c/n:4.0f}%  ' + '  '.join(f'{by.get(p, 0):6d}' for p in pairs))
print(f'{"TOTAL":26s}        {tot["n"]:5d}  {tot["c"]:5d} {100*tot["c"]/tot["n"]:4.0f}%  ' + '  '.join(f'{tot.get(p, 0):6d}' for p in pairs))
