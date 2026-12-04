# Short-window export of the app's HuBERT phoneme aligner for Sing mode's live scoring.
# Same model, label grouping, precision and output contract as the shipped aligner
# (Kioku release aligner-hubert-v1, export_coreml.py), but a fixed WINDOW_SEC input instead of
# 32 s, so the phone can score the last few seconds of the user's singing every fraction of a
# second. Usage: .venv-export/bin/python export_sing_coreml.py [window_sec=4]
import os, sys, json, urllib.request, numpy as np, torch, coremltools as ct
from transformers import AutoModelForCTC

NAME = 'prj-beatrice/japanese-hubert-base-phoneme-ctc-v4'
WINDOW_SEC = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
N = int(16000 * WINDOW_SEC)
OUT = 'HubertPhonemeSing'

# The app's 42 labels (CTCEmissions.labels) and the upstream OpenJTalk tokens each one sums over:
# devoiced I/U fold into i/u, pau+sil become the '*' star, UNK/SOS/EOS are dropped.
LABELS = '-aiueoNQkgsztdnhbpmyrwfjvSCTKGYHBPMRDUFWX*'
MULTI = {'-': ['PAD'], 'i': ['i', 'I'], 'u': ['u', 'U'], 'Q': ['cl'], '*': ['pau', 'sil'],
         'S': ['sh'], 'C': ['ch'], 'T': ['ts'], 'K': ['ky'], 'G': ['gy'], 'Y': ['ny'], 'H': ['hy'],
         'B': ['by'], 'P': ['py'], 'M': ['my'], 'R': ['ry'], 'D': ['dy'], 'U': ['ty'], 'F': ['fy'],
         'W': ['kw'], 'X': ['gw']}
vocab = json.load(urllib.request.urlopen(f'https://huggingface.co/{NAME}/raw/main/vocab.json'))
groups = [[vocab[t] for t in MULTI.get(l, [l])] for l in LABELS]
covered = sorted(i for g in groups for i in g)
assert len(set(covered)) == len(covered), 'a token is in two groups'
assert set(vocab.values()) - set(covered) == {vocab['UNK'], vocab['SOS'], vocab['EOS']}, 'unexpected leftover tokens'

model = AutoModelForCTC.from_pretrained(NAME, attn_implementation='eager').eval()
W = torch.zeros(len(LABELS), len(vocab))
for r, g in enumerate(groups): W[r, g] = 1.0

class App(torch.nn.Module):
    def __init__(s): super().__init__(); s.m = model; s.register_buffer('mask', torch.log(W))   # log(0) = -inf outside a group
    def forward(s, x):
        lp = torch.log_softmax(s.m(x).logits, -1)                          # [1, T, V]
        out = torch.logsumexp(lp[:, :, None, :] + s.mask[None, None], -1)  # [1, T, L]
        return torch.clamp(out, min=-1e4)

# Plain fp16 overflows to whole-frame NaNs; norms and reductions stay fp32 as in the shipped export.
FP32 = {'layer_norm', 'instance_norm', 'batch_norm', 'reduce_mean', 'reduce_sum', 'reduce_l2_norm', 'softmax',
        'reduce_log_sum_exp', 'sqrt', 'rsqrt', 'pow', 'real_div', 'square'}
with torch.inference_mode(): tr = torch.jit.trace(App().eval(), torch.zeros(1, N))
ml = ct.convert(tr, inputs=[ct.TensorType(name='audio', shape=(1, N), dtype=np.float32)], outputs=[ct.TensorType(name='logprobs')],
                compute_precision=ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type not in FP32),
                minimum_deployment_target=ct.target.iOS17, convert_to='mlprogram')
ml.save(f'{OUT}.mlpackage')
os.system(f'rm -rf {OUT}.mlmodelc && xcrun coremlcompiler compile {OUT}.mlpackage . > /dev/null')
print('exported', OUT, 'window', WINDOW_SEC, 's')
