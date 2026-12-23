# Installs consensus/<title>.srt as Kioku alignment fixtures in fixtures/, which belongs to the private
# alignment-data repo; Kioku's test build copies them from there. A song's fixture is found by matching
# its lyric text (oracles/<title>.txt) to an existing <slug>.note.txt; songs without a fixture get
# one created from the oracle mp3/txt and the tsukiiro tolerance file.
import os, re, glob, shutil, unicodedata, pykakasi
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'fixtures')
kks = pykakasi.kakasi()
def norm(s): return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s))
notes = {norm(open(p, encoding='utf-8').read()): os.path.basename(p)[:-9] for p in glob.glob(f'{D}/*.note.txt')}
for srt in sorted(glob.glob(f'{HERE}/consensus/*.srt')):
    title = os.path.basename(srt)[:-4]
    txt = f'{HERE}/oracles/{title}.txt'
    slug = notes.get(norm(open(txt, encoding='utf-8').read())) if os.path.exists(txt) else ('tsukiiro-chainon' if 'チェイノン' in title else None)
    if slug is None:
        s = unicodedata.normalize('NFKD', ' '.join(i['hepburn'] for i in kks.convert(title))).encode('ascii', 'ignore').decode().lower()
        slug = re.sub(r'[^a-z0-9]+', '-', s).strip('-')
        shutil.copy(f'{HERE}/oracles/{title}.mp3', f'{D}/{slug}.audio.mp3'); shutil.copy(txt, f'{D}/{slug}.note.txt')
        shutil.copy(f'{D}/tsukiiro-chainon.tolerance.json', f'{D}/{slug}.tolerance.json')
    shutil.copy(srt, f'{D}/{slug}.ground-truth.srt')
    if os.path.exists(srt[:-4] + '.words.json'): shutil.copy(srt[:-4] + '.words.json', f'{D}/{slug}.words.json')
    n = open(srt, encoding='utf-8').read().count('-->') - open(srt, encoding='utf-8').read().count('00:00:00,000 --> 00:00:00,000')
    print(f'{slug:28s} <- {title} ({n} confirmed lines)')
