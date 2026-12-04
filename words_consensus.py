# Word-level reference on top of consensus.py: for every kakasi chunk (the MMS pass's unit) of every
# lyric line, votes are the chunk's first-character start from Whisper (stable-ts word timestamps in
# the iCloud / oracles-vad0 .json), wav2vec2 (xlsr/<title>.json chars) and MMS (mms/<title>.json
# chars); the same two-family rule as line starts confirms a chunk. Writes
# consensus/<title>.words.json: one array per lyric line (note order) of {off, len, start}, UTF-16.
import os, re, glob, json, unicodedata
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'consensus.py')).read().split('rows = []')[0])

def skip(ch): return ch.isspace() or unicodedata.category(ch).startswith('P') or ch in '～♪'
def whisper_chars(lines, p):
    # per note line: {utf16 offset: start} from the segment whose text equals the line, char by char
    if not os.path.exists(p): return None
    segs = json.load(open(p))['segments']; out, si = [], 0
    for line in lines:
        hit = next((k for k in range(si, len(segs)) if norm(segs[k]['text']) == norm(line)), None)
        if hit is None: out.append({}); continue
        si = hit + 1
        stream = [(c, w['start']) for w in segs[hit].get('words', []) for c in w['word'] if not skip(c)]
        cmap, off, k, ok = {}, 0, 0, True
        for ch in line:
            if not skip(ch):
                if k < len(stream) and unicodedata.normalize('NFKC', stream[k][0]) == unicodedata.normalize('NFKC', ch): cmap[off] = stream[k][1]; k += 1
                else: ok = False; break
            off += len(ch.encode('utf-16-le')) // 2
        out.append(cmap if ok else {})
    return out

tot = {'n': 0, 'c': 0}
for jp in sorted(glob.glob(f'{HERE}/xlsr/*.json')):
    title = os.path.basename(jp)[:-5]
    X = json.load(open(jp)); M = json.load(open(f'{HERE}/mms/{title}.json')); lines = [r['line'] for r in X]
    W = {'W1': whisper_chars(lines, f'{ICLOUD}/{title}.json'), 'W0': whisper_chars(lines, f'{HERE}/oracles-vad0/{title}.json')}
    W = {k: v for k, v in W.items() if v}
    res, n, c = [], 0, 0
    for i, line in enumerate(lines):
        offs = sorted(int(o) for o in M[i].get('chars', {}))
        length16 = len(line.encode('utf-16-le')) // 2; words = []
        for j, off in enumerate(offs):
            votes = {'X': X[i]['chars'].get(str(off)), 'M': M[i]['chars'].get(str(off))}
            for k, w in W.items(): votes[k] = w[i].get(off)
            votes = {k: v for k, v in votes.items() if v is not None}
            s, _ = decide(votes); n += 1
            if s is not None: c += 1; words.append({'off': off, 'len': (offs[j + 1] if j + 1 < len(offs) else length16) - off, 'start': round(s, 3)})
        res.append(words)
    json.dump(res, open(f'{OUT}/{title}.words.json', 'w'), ensure_ascii=False)
    tot['n'] += n; tot['c'] += c
    print(f'{title:26s} votes {"".join(sorted(W))}XM  chunks {n:5d}  confirmed {c:5d} ({100*c/max(n,1):3.0f}%)')
print(f'{"TOTAL":26s}               chunks {tot["n"]:5d}  confirmed {tot["c"]:5d} ({100*tot["c"]/max(tot["n"],1):3.0f}%)')
