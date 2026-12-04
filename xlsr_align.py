# Independent line-start reference: forced-align each song's lyric lines with a Japanese
# wav2vec2 XLSR CTC model (jonatasgrosman/wav2vec2-large-xlsr-53-japanese) over the vocal stem.
# Writes xlsr/<title>.srt and xlsr/<title>.json (per-line first-char start, last-char end, seconds).
# Stems: the phone's cached .f32 (stems/phone via stemkeys.json) or stems/htdemucs/<title>/vocals.wav.
import os, sys, json, re, unicodedata, glob
import numpy as np, torch, torchaudio, pykakasi
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

T = '/Users/matthewmorrone/Projects/alignment'
HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, 'oracles'); OUT = os.path.join(HERE, 'xlsr'); os.makedirs(OUT, exist_ok=True)
FIX = '/Users/matthewmorrone/Projects/Kioku/KiokuTests/Fixtures/alignment'
MODEL = 'jonatasgrosman/wav2vec2-large-xlsr-53-japanese'
SR = 16000; WIN = 30.0; OVL = 2.0; FRAME = 0.02
kks = pykakasi.kakasi()
stemkeys = json.load(open(f'{HERE}/stemkeys.json'))

ALIAS = {'月色チェイノン': 'tsukiiro-chainon'}  # fixture slugs that aren't pykakasi's reading of the title
def slugify(title):
    if title in ALIAS: return ALIAS[title]
    s = unicodedata.normalize('NFKD', ' '.join(i['hepburn'] for i in kks.convert(title))).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '-', s).strip('-')

def load_stem(title):
    slug = slugify(title)
    key = stemkeys.get(slug)
    p = f'{HERE}/stems/phone/{key}' if key else None
    if p and os.path.exists(p):
        wav = torch.from_numpy(np.fromfile(p, dtype=np.float32)); sr = 44100
    else:
        p = os.path.join(HERE, 'stems/htdemucs', title, 'vocals.wav')
        if not os.path.exists(p): return None
        w, sr = torchaudio.load(p); wav = w.mean(0)
    return torchaudio.functional.resample(wav, sr, SR)

def read_lines(title):
    p = os.path.join(O, f'{title}.txt')
    if not os.path.exists(p): p = os.path.join(FIX, f'{slugify(title)}.note.txt')
    return [l.strip() for l in open(p, encoding='utf-8') if l.strip()]

def tokenize(lines, vocab):
    # per line: list of token ids; chars missing from the vocab fall back to their hiragana reading.
    # chars[line] maps each tokenized character's UTF-16 offset to its first token index.
    ids, spans, chars, missing = [], [], [], 0
    for line in lines:
        start = len(ids); cmap = {}; off = 0
        for ch in line:
            n0 = len(ids)
            if not (ch.isspace() or unicodedata.category(ch).startswith('P')):
                if ch in vocab: ids.append(vocab[ch])
                else:
                    for r in ''.join(i['hira'] for i in kks.convert(ch)):
                        if r in vocab: ids.append(vocab[r])
                        else: missing += 1
            if len(ids) > n0: cmap[off] = n0
            off += len(ch.encode('utf-16-le')) // 2
        spans.append((start, len(ids))); chars.append(cmap)
    return ids, spans, chars, missing

def emissions(model, proc, wav, device):
    n = len(wav); win = int(WIN * SR); ovl = int(OVL * SR); hop = win - ovl
    out = []; pos = 0
    while True:
        seg = wav[pos:pos + win]
        x = proc(seg.numpy(), sampling_rate=SR, return_tensors='pt').input_values.to(device)
        with torch.no_grad(): lp = torch.log_softmax(model(x).logits[0].float().cpu(), -1)
        keep_lo = 0 if pos == 0 else int(OVL / 2 / FRAME)
        keep_hi = lp.shape[0] if pos + win >= n else lp.shape[0] - int(OVL / 2 / FRAME)
        out.append(lp[keep_lo:keep_hi])
        if pos + win >= n: break
        pos += hop
    return torch.cat(out)

def main():
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    proc = Wav2Vec2Processor.from_pretrained(MODEL); model = Wav2Vec2ForCTC.from_pretrained(MODEL).to(device).eval()
    vocab = proc.tokenizer.get_vocab(); blank = proc.tokenizer.pad_token_id
    titles = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{O}/*.txt')) + ['月色チェイノン']
    if len(sys.argv) > 1: titles = sys.argv[1:]
    for title in titles:
        outp = os.path.join(OUT, f'{title}.json')
        if os.path.exists(outp): continue
        wav = load_stem(title)
        if wav is None: print(f'{title}: no stem'); continue
        lines = read_lines(title); ids, spans, chars, missing = tokenize(lines, vocab)
        lp = emissions(model, proc, wav, device)
        ali, _ = torchaudio.functional.forced_align(lp[None], torch.tensor([ids]), blank=blank)
        spans_tok = torchaudio.functional.merge_tokens(ali[0], torch.zeros(len(ali[0])), blank=blank)
        res = []
        for (a, b), line, cmap in zip(spans, lines, chars):
            if b <= a: res.append({'line': line, 'start': None, 'end': None, 'chars': {}}); continue
            res.append({'line': line, 'start': round(spans_tok[a].start * FRAME, 3), 'end': round(spans_tok[b - 1].end * FRAME, 3),
                        'chars': {str(off): round(spans_tok[t].start * FRAME, 3) for off, t in cmap.items()}})
        json.dump(res, open(outp, 'w'), ensure_ascii=False, indent=1)
        with open(os.path.join(OUT, f'{title}.srt'), 'w') as f:
            for i, r in enumerate(res, 1):
                if r['start'] is None: continue
                fmt = lambda s: f'{int(s//3600):02d}:{int(s%3600//60):02d}:{int(s%60):02d},{int(round((s%1)*1000)):03d}'
                f.write(f'{i}\n{fmt(r["start"])} --> {fmt(max(r["end"], r["start"]+0.3))}\n{r["line"]}\n\n')
        print(f'{title}: {len(lines)} lines, {len(ids)} tokens, {missing} unmapped chars, {lp.shape[0]} frames, {device}')

if __name__ == "__main__": main()
