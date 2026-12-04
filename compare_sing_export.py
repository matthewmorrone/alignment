# Checks the Sing-mode short-window export against the shipped 32 s aligner on the same audio:
# label agreement (argmax per frame) and log-prob drift in each short window's interior, plus
# per-call latency. Usage: compare_sing_export.py <shipped.mlmodelc> <sing.mlmodelc> <16k mono f32 wav>
import sys, time, numpy as np, coremltools as ct

def read_wav_f32(path):
    b = open(path, 'rb').read(); i = 12
    while i < len(b):
        cid, size = b[i:i+4], int.from_bytes(b[i+4:i+8], 'little')
        if cid == b'data': return np.frombuffer(b[i+8:i+8+size], dtype='<f4')
        i += 8 + size + (size & 1)
    raise SystemExit('no data chunk')

shipped_path, sing_path, wav = sys.argv[1:4]
audio = read_wav_f32(wav)
big = ct.models.CompiledMLModel(shipped_path, compute_units=ct.ComputeUnit.CPU_ONLY)
small = ct.models.CompiledMLModel(sing_path, compute_units=ct.ComputeUnit.CPU_ONLY)
BN = 512000; SN = small.get_spec().description.input[0].type.multiArrayType.shape[-1] if hasattr(small, 'get_spec') else None

def run(m, x, n):
    buf = np.zeros(n, np.float32); buf[:len(x)] = x[:n]
    return np.asarray(m.predict({'audio': buf[None]})['logprobs'])[0].astype(np.float32)

ref = run(big, audio[:BN], BN)                       # [1599, 42], 32 s
ref_fs = 32.0 / ref.shape[0]
probe = run(small, audio[:64000], 64000)             # discover the short window's frame count
win_sec = 4.0; SN = 64000; fs = win_sec / probe.shape[0]
print('shipped frames', ref.shape, 'sing frames', probe.shape, 'frame ms', round(ref_fs * 1000, 2), round(fs * 1000, 2))

agree = total = 0; drift = []
for t in np.arange(2.0, 26.0, 1.0):                  # windows fully inside the reference's interior
    lp = run(small, audio[int(t * 16000):], SN)
    for f in range(int(0.5 / fs), int((win_sec - 0.5) / fs)):  # skip each window's edge half-seconds
        rf = int(round((t + f * fs) / ref_fs))
        agree += int(lp[f].argmax() == ref[rf].argmax()); total += 1
        top = ref[rf].argmax(); drift.append(abs(lp[f, top] - ref[rf, top]))
print(f'argmax agreement {agree}/{total} = {100 * agree / total:.1f}%   median |Δ log p(top)| {np.median(drift):.3f}')

for name, m, n in (('shipped 32 s', big, BN), ('sing 4 s', small, SN)):
    run(m, audio, n); ts = []
    for _ in range(10):
        a = time.perf_counter(); run(m, audio, n); ts.append(time.perf_counter() - a)
    print(f'{name}: median {1000 * np.median(ts):.0f} ms per call (Mac, CPU only)')
