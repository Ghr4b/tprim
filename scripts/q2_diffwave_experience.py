"""Q2.d : vocodage DiffWave sur trois extraits LJSpeech. Voir experience.md.

Sans argument : récupérer les petits fichiers vérifiés et exécuter la synthèse,
puis mesurer et tracer. --analyse : réutiliser les sorties float32 déjà calculées.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
from scipy.io import wavfile
from scipy.signal import get_window, resample_poly

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'research_notes' / 'Étude expérimentale de DiffWave'
REV = '04d306972b4c4dd296f7cf7bd243238010a0608f'
HF = f'https://huggingface.co/speechbrain/tts-diffwave-ljspeech/resolve/{REV}/'
LJ = 'https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/'
FILES = {
    'diffwave.ckpt': (HF, 'b434ac56f45486ec899e4ef50fb1bab09443bbe4ccc844acae35486e89541fc2'),
    'LJ001-0002.wav': (LJ, '6563390fa42121eeeab15f49fa91fd26afe000022bfdaaa882f06224ad549599'),
    'LJ001-0013.wav': (LJ, '5e54634a3612eea474a0a48bc9788e769d52803ca386504c2c17a647bafb3584'),
    'LJ001-0011.wav': (LJ, '3f919a050cf54a2aefdbd11c198a680fbbe0c45e46477ad0d6549c883cbc21c2'),
}
IDS = [Path(f).stem for f in FILES if f.endswith('.wav')]
FS, HOP, FFT, N = 22050, 256, 1024, 144 * 256
FAST = [0.0001, 0.001, 0.01, 0.05, 0.2, 0.5]
MODES = ['bruit_entree', 'propre_50', 'propre_6', 'bruit_6']


def fetch(cache):
    for name, (base, checksum) in FILES.items():
        path = cache / name
        if not path.exists():
            with urlopen(base + name, timeout=90) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f'SHA-256 incorrect : {path}')


def signals(cache, index):
    fs, pcm = wavfile.read(cache / (IDS[index] + '.wav'))
    assert fs == FS and pcm.dtype == np.int16 and pcm.ndim == 1 and len(pcm) >= N
    x = pcm[:N].astype(np.float32) / 32768
    z = np.random.default_rng(2400 + index).standard_normal(N)
    z *= np.linalg.norm(x.astype(float)) / (np.linalg.norm(z) * 10**(10/20))
    noisy = (x + z).astype(np.float32)
    assert np.max(np.abs(noisy)) < 1
    return x, noisy


def infer(cache):
    import torch
    from speechbrain.lobes.models.DiffWave import DiffWave, DiffWaveDiffusion
    from speechbrain.lobes.models.HifiGAN import mel_spectogram
    from speechbrain.nnet.diffusion import GaussianNoise

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = DiffWave(80, 30, 64, 10, 50).eval()
    model.load_state_dict(torch.load(cache / 'diffwave.ckpt', map_location='cpu', weights_only=True), strict=True)
    diffusion = DiffWaveDiffusion(model, 50, GaussianNoise(), 0.0001, 0.05).eval()
    print('Paramètres chargés :', sum(v.numel() for v in model.parameters()), flush=True)

    def mel(wave):
        spec = mel_spectogram(FS, HOP, FFT, FFT, 80, 0, 8000, 1., False,
                              'slaney', 'slaney', True, torch.from_numpy(wave))
        return spec[None, :, :N//HOP].contiguous()

    def decode(spec, steps):
        return diffusion.inference(unconditional=False, scale=HOP, condition=spec,
                                   fast_sampling=(steps == 6), fast_sampling_noise_schedule=FAST)

    with torch.inference_mode():
        torch.manual_seed(999)
        decode(mel(signals(cache, 0)[0]), 6)  # même taille, hors chronométrage
        for i, uid in enumerate(IDS):
            x, noisy = signals(cache, i)
            inputs = {'propre': mel(x), 'bruit': mel(noisy)}
            # Alterner l'ordre des deux calendriers propres suivant la phrase.
            order = ['propre_50', 'propre_6', 'bruit_6'] if i % 2 == 0 else ['propre_6', 'propre_50', 'bruit_6']
            for mode in order:
                kind, count = mode.split('_')
                spec, steps = inputs[kind], int(count)
                torch.manual_seed(8500 + i)  # bruit initial identique ; mêmes tirages pour les deux synthèses à 6 pas
                tic = time.perf_counter()
                y = decode(spec, steps)
                elapsed = time.perf_counter() - tic
                y = y.reshape(-1).numpy()
                assert y.shape == x.shape and np.isfinite(y).all() and y.std() > 1e-5
                np.save(cache / f'{uid}-{mode}.npy', y)
                (cache / f'{uid}-{mode}.json').write_text(json.dumps({'seconds': elapsed}))
                print(f'{uid} {mode:10s} {elapsed:.3f} s', flush=True)


def power(x):
    # Hann périodique, transformée non normalisée, centrée, zéros aux bords.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, FFT//2), FFT)[::HOP]
    return np.abs(np.fft.rfft(frames * get_window('hann', FFT), axis=1)).T**2


def analyse(cache, partial=False):
    from pystoi import stoi
    from pesq import pesq
    import matplotlib.pyplot as plt
    import soundfile as sf

    rows, example = [], {}
    for i, uid in enumerate(IDS):
        x, noisy = signals(cache, i)
        ref = power(x)
        snr = 20 * np.log10(np.linalg.norm(x.astype(float))/np.linalg.norm((noisy-x).astype(float)))
        assert abs(snr - 10) < 1e-5
        if i == 0:
            example['original'] = ref
            audio_dir = RESULTS / 'ecoute'
            audio_dir.mkdir(parents=True, exist_ok=True)
            sf.write(audio_dir/f'{uid}-original.flac', x, FS, subtype='PCM_16')
        for mode in MODES:
            elapsed = None
            if mode == 'bruit_entree':
                y = noisy
            else:
                if partial and not (cache / f'{uid}-{mode}.json').exists():
                    continue
                y = np.load(cache / f'{uid}-{mode}.npy')
                elapsed = json.loads((cache / f'{uid}-{mode}.json').read_text())['seconds']
            p = power(y)
            delta = 10*np.log10((ref + 1e-10)/(p + 1e-10))
            lsd = np.mean(np.sqrt(np.mean(delta**2, axis=0)))
            score = stoi(x, y, FS, extended=False)
            quality = pesq(16000, resample_poly(x, 320, 441), resample_poly(y, 320, 441), 'wb')
            row = dict(phrase=uid, condition=mode, duree_s=N/FS, rsb_entree_db=snr if mode.startswith('bruit') else None,
                       lsd_db=lsd, stoi=score, pesq_wb=quality, inference_s=elapsed, rtf=elapsed/(N/FS) if elapsed else None)
            rows.append(row)
            if i == 0:
                example[mode] = p
                sf.write(audio_dir/f'{uid}-{mode}.flac', y, FS, subtype='PCM_16')
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS/'mesures.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for mode in MODES:
        vals = [r for r in rows if r['condition'] == mode]
        if not vals:
            continue
        print(mode, {k:round(float(np.mean([r[k] for r in vals])), 5) for k in ('lsd_db','stoi','pesq_wb','inference_s','rtf') if vals[0][k] is not None})

    # Une seule référence de niveau pour les cinq panneaux : maximum STFT du signal propre.
    modes = ['original', 'propre_50', 'propre_6', 'bruit_entree', 'bruit_6']
    if not all(mode in example for mode in modes):
        return
    fig, axes = plt.subplots(5, 1, figsize=(8, 8.4), sharex=True, sharey=True, layout='constrained')
    labels = ['(a) Parole originale', '(b) Resynthèse propre · 50 étapes', '(c) Resynthèse propre · 6 étapes',
              '(d) Entrée bruitée · +10 dB', '(e) Resynthèse de l’entrée bruitée · 6 étapes']
    for ax, mode, label in zip(axes, modes, labels):
        db = 10*np.log10(np.maximum(example[mode]/example['original'].max(), 1e-12))
        im = ax.pcolormesh(np.arange(db.shape[1])*HOP/FS, np.fft.rfftfreq(FFT, 1/FS)/1000,
                           db, shading='auto', rasterized=True, cmap='magma', vmin=-80, vmax=0)
        ax.set_title(label, loc='left', fontsize=10); ax.set_yticks([0, 4, 8]); ax.set_ylim(0, FS/2000); ax.set_xlim(0, N/FS)
    axes[-1].set_xlabel('Temps (s)'); fig.supylabel('Fréquence (kHz)', fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.9, label='Niveau relatif au pic spectral de l’original (dB)')
    (ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures'/'q2_diffwave_spectrogrammes.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/opencode/diffwave'))
    parser.add_argument('--analyse', action='store_true', help='analyser les sorties déjà générées')
    parser.add_argument('--partiel', action='store_true', help='mesurer seulement les sorties disponibles, sans relancer la synthèse')
    args = parser.parse_args(); args.cache.mkdir(parents=True, exist_ok=True)
    fetch(args.cache)
    if not (args.analyse or args.partiel):
        infer(args.cache)
    analyse(args.cache, partial=args.partiel)
