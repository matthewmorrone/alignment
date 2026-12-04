# Third line-start vote: Meta MMS forced aligner (torchaudio MMS_FA, fp32, 32 s windows) over the
# hepburn romanization of each line, on the same stems xlsr_align.py uses. Writes mms/<title>.json
# in the same per-line {line,start,end} format. This is the app's own model family, so it is a
# tie-breaker between Whisper and wav2vec2, never the sole confirmer.
import os, sys, json, glob
import torch, torchaudio, pykakasi
from torchaudio.pipelines import MMS_FA as bundle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlsr_align as X
OUT = os.path.join(X.HERE, 'mms'); os.makedirs(OUT, exist_ok=True)
SR = 16000; WIN = 32.0; OVL = 2.0; FRAME = 0.02
kks = pykakasi.kakasi()

def emissions(model, wav, device):
    n = len(wav); win = int(WIN * SR); ovl = int(OVL * SR); hop = win - ovl
    out = []; pos = 0
    while True:
        seg = wav[pos:pos + win][None].to(device)
        with torch.no_grad(): em, _ = model(seg)
        lp = torch.log_softmax(em[0].float().cpu(), -1)
        keep_lo = 0 if pos == 0 else int(OVL / 2 / FRAME)
        keep_hi = lp.shape[0] if pos + win >= n else lp.shape[0] - int(OVL / 2 / FRAME)
        out.append(lp[keep_lo:keep_hi])
        if pos + win >= n: break
        pos += hop
    return torch.cat(out)

def main():
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = bundle.get_model(with_star=False).to(device).eval(); d = bundle.get_dict(star=None)
    titles = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{X.OUT}/*.json'))
    if len(sys.argv) > 1: titles = sys.argv[1:]
    for title in titles:
        outp = os.path.join(OUT, f'{title}.json')
        if os.path.exists(outp): continue
        wav = X.load_stem(title)
        if wav is None: print(f'{title}: no stem'); continue
        lines = X.read_lines(title); ids, spans, chars = [], [], []
        for line in lines:
            # one romaji run per kakasi chunk; chars[line] maps each chunk's first UTF-16 offset to its first token
            start = len(ids); cmap = {}; off = 0
            for item in kks.convert(line):
                n0 = len(ids); ids += [d[c] for c in item['hepburn'].lower() if c in d and d[c] != 0]  # id 0 is the CTC blank ('-')
                if len(ids) > n0: cmap[off] = n0
                off += len(item['orig'].encode('utf-16-le')) // 2
            spans.append((start, len(ids))); chars.append(cmap)
        lp = emissions(model, wav, device)
        ali, _ = torchaudio.functional.forced_align(lp[None], torch.tensor([ids]), blank=0)
        toks = torchaudio.functional.merge_tokens(ali[0], torch.zeros(len(ali[0])), blank=0)
        res = []
        for (a, b), line, cmap in zip(spans, lines, chars):
            if b <= a: res.append({'line': line, 'start': None, 'end': None, 'chars': {}}); continue
            res.append({'line': line, 'start': round(toks[a].start * FRAME, 3), 'end': round(toks[b - 1].end * FRAME, 3),
                        'chars': {str(off): round(toks[t].start * FRAME, 3) for off, t in cmap.items()}})
        json.dump(res, open(outp, 'w'), ensure_ascii=False, indent=1)
        print(f'{title}: {len(lines)} lines, {len(ids)} tokens, {lp.shape[0]} frames, {device}')

if __name__ == '__main__': main()
