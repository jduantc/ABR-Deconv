"""DPS vs TMPD vs baselines on three EEG backgrounds, with identical pulse train, truths, splits and model.

  quiet   our realistic source: the same subjects' recorded EEG from before the first playback (no stimulus);
          exp205 is dropped because its playback starts at 2.4 s
  active  the robust-architecture study's source: recorded EEG after the first playback began (contains real
          evoked activity and an unmatched stimulus), validation exp102-104, test exp201-207 (study's split)
  white   filtered white noise with each record's RMS matched to the corresponding quiet record

All three use the study's fixed 4 kHz-left pulse train (from exp302) and its synthetic ABR truths
(generate_responses, seeds 65823 validation / 65824 test). Guidance strength and ridge strength are tuned on the
validation subjects only; spectral whitening weights come from validation backgrounds only.

    PYTHONPATH=<root>:<root>/experiments:<h5py dir> $GPU/.venv/bin/python -m diffusion.compare_tmpd_sources \
        --checkpoint <unet .pt> --source active --duration 5
"""

import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import sosfilt, welch

import realistic_eeg as data
from diffusion.compare_tmpd import SCALE, load_leo_model, run
from data.synthetic import generate_responses as train_waveforms

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("abr_eeg_pipeline", ROOT / "deconv/abr_eeg_pipeline.py")
pipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pipe)

STUDY_VALIDATION = ["sub-exp102", "sub-exp103", "sub-exp104"]
STUDY_TEST = ["sub-exp201", "sub-exp202", "sub-exp203", "sub-exp204", "sub-exp205", "sub-exp207"]
QUIET_TEST = [s for s in STUDY_TEST if s != "sub-exp205"]  # exp205 playback starts at 2.4 s: no quiet window
GRIDS = {"dps": [1, 3, 10, 30, 100, 300, 1000], "tmpd": [0.0625, 0.125, 0.25, 0.5, 1, 2, 4],
         "tmpd_diag": [0.0625, 0.125, 0.25, 0.5, 1, 2, 4]}


def make_matrix(duration):
    """The study's pulse train (exp302 stimulus, regressor 6) turned into the filtered forward matrix."""
    src = data.source("sub-exp302")
    _, _, _, meta = data.pulse_source(src)
    with data.h5py.File(meta["stimulus_file"]) as f:
        h = f["expyfun"]
        fs = float(np.asarray(h["key_fs"][()]).reshape(-1)[0])
        indices = np.asarray(h["key_pulseinds_true"]["idx_6"][()])
    length = int(duration * data.FS)
    times = (indices / fs / meta["clock_adjust"] * data.FS).astype(int)
    pulses = np.zeros(data.GUARD + length, dtype=np.float32)
    times = times[(times >= 0) & (times < len(pulses))]
    np.add.at(pulses, times, 1)
    raw = data.stimulus_matrix(pulses).numpy().astype(np.float64)
    matrix = sosfilt(data.filters(), raw, axis=0)[data.GUARD:]
    matrix -= matrix.mean(axis=0, keepdims=True)
    return matrix


def _background(subject, duration, mode):
    """Study loader (robust_architecture_comparison.load_background) with a choice of window.
    active: 1.5 s after the first playback begins. quiet: 1.5 s into the recording, before any playback."""
    import re
    header = sorted((data.DATA / subject / "eeg").glob("*_eeg.vhdr"))[0]
    text = header.read_text(encoding="utf-8-sig")
    cols = re.findall(r"^Ch\d+=([^,]+),[^,]*,([\d.]+),([^\r\n]+)", text, re.M)
    assert [c[0] for c in cols] == ["FCzA1", "FCz", "A2"] and "SamplingInterval=100" in text
    resolution = np.array([float(c[1]) for c in cols])
    raw = np.memmap(header.with_suffix(".eeg"), dtype="<f4", mode="r").reshape(-1, 3)
    with Path(str(header).replace("_eeg.vhdr", "_events.tsv")).open() as f:
        events = list(csv.DictReader(f, delimiter="\t"))
    first = min(int(e["sample_corrected"]) for e in events if e["trial_type"] == "stimulus_start")
    length = int(duration * data.FS)
    start = first + 15000 if mode == "active" else 15000
    if mode == "quiet":
        assert start + length < first - data.FS // 2, f"quiet window too close to playback: {subject}"
    segment = raw[start - data.GUARD:start + length]
    assert len(segment) == length + data.GUARD, f"segment too short: {subject}"
    y = pipe.reference_channels_uv(segment, resolution)
    background = sosfilt(pipe.recording_filter_sos(), y)[data.GUARD:]
    return background - background.mean()


def backgrounds(source, subjects, duration, quiet_reference=None):
    if source in ("active", "quiet"):
        return np.stack([_background(s, duration, source) for s in subjects])
    rng = np.random.default_rng(4242)
    length = int(duration * data.FS)
    out = []
    for i in range(len(subjects)):
        white = sosfilt(data.filters(), rng.normal(size=data.GUARD + length))[data.GUARD:]
        white -= white.mean()
        out.append(white * data.rms(quiet_reference[i]) / data.rms(white))
    return np.stack(out)


def case(source, subjects, reference_subjects, duration, matrix, wave_seed, study_subjects, truths_per_subject):
    """Every subject background is paired with K different synthetic truths (truth and noise are independent),
    which multiplies the number of test records. Truth k of subject j is pool[j + k * len(study_subjects)], so
    k = 0 is the study's original truth and sources stay paired by subject. Records are subject-major."""
    waves, zero = generate_waves(wave_seed)
    pool = waves[~zero].astype(float) * .1
    reference = backgrounds("quiet", reference_subjects, duration) if source == "white" else None
    noise = backgrounds(source, subjects, duration, reference)
    truth, bg, owner = [], [], []
    for i, subject in enumerate(subjects):
        j = study_subjects.index(subject)
        for k in range(truths_per_subject):
            truth.append(pool[j + k * len(study_subjects)])
            bg.append(noise[i])
            owner.append(i)
    truth, noise = np.stack(truth), np.stack(bg)
    return {"matrix": matrix, "truth": truth, "noise": noise, "eeg": truth @ matrix.T + noise, "subject": np.array(owner)}


def generate_waves(seed):
    return data.generate_responses(100, seed)


def spectral_weights(noise, fs=data.FS):
    n = noise.shape[1]
    f, p = welch(noise, fs=fs, nperseg=1000, noverlap=500, axis=1)
    p = p.mean(0)
    target = np.fft.rfftfreq(n, 1 / fs)
    psd = np.interp(target, f, p)
    band = (target >= 30) & (target <= 2000)
    floor = float(np.quantile(psd[band], .1))
    w = np.zeros_like(psd)
    w[band] = 1 / np.sqrt(np.maximum(psd[band], floor))
    w[band] /= np.sqrt(np.mean(w[band] ** 2))
    return w


def whiten(obs, w):
    n = obs["eeg"].shape[1]
    out = dict(obs)
    out["matrix"] = np.fft.irfft(np.fft.rfft(obs["matrix"], axis=0) * w[:, None], n=n, axis=0)
    out["eeg"] = np.fft.irfft(np.fft.rfft(obs["eeg"], axis=1) * w[None, :], n=n, axis=1)
    out["noise"] = np.fft.irfft(np.fft.rfft(obs["noise"], axis=1) * w[None, :], n=n, axis=1)
    return out


def per_record(estimate, truth):
    err = estimate - truth
    rmse = np.sqrt((err ** 2).mean(-1))
    power = (truth ** 2).sum(-1)
    snr = 10 * np.log10(power / (err ** 2).sum(-1))
    return rmse, snr


def wiener(obs, sigma, train):
    """Gaussian-prior posterior mean. sigma: scalar or one noise std per record."""
    cov = np.cov(train.T) + 1e-10 * np.eye(256)
    inv_cov, mu, A = np.linalg.inv(cov), train.mean(0), obs["matrix"]
    gram, cross = A.T @ A, A.T @ obs["eeg"].T
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (len(obs["eeg"]),))
    out = []
    for i, sd in enumerate(sigma):
        out.append(np.linalg.solve(gram / sd ** 2 + inv_cov, cross[:, i] / sd ** 2 + inv_cov @ mu))
    return np.stack(out)


def ridge(obs, lam):
    A = obs["matrix"]
    gram = A.T @ A
    return np.linalg.solve(gram + lam * np.trace(gram) / 256 * np.eye(256), A.T @ obs["eeg"].T).T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--source", choices=["quiet", "active", "white"], required=True)
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--val-samples", type=int, default=2)
    p.add_argument("--truths", type=int, default=8, help="truths per test subject")
    p.add_argument("--val-truths", type=int, default=4, help="truths per validation subject")
    p.add_argument("--jacobian-every", type=int, default=4)
    p.add_argument("--no-whiten", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    model = load_leo_model(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")

    matrix = make_matrix(args.duration)
    v_sub = STUDY_VALIDATION
    t_sub = STUDY_TEST if args.source == "active" else QUIET_TEST
    val = case(args.source, v_sub, STUDY_VALIDATION, args.duration, matrix, 65823, STUDY_VALIDATION, args.val_truths)
    test = case(args.source, t_sub, QUIET_TEST, args.duration, matrix, 65824, STUDY_TEST, args.truths)
    w = np.ones(matrix.shape[0] // 2 + 1) if args.no_whiten else spectral_weights(val["noise"])
    v, t = whiten(val, w), whiten(test, w)
    # Noise level of each recording, estimated from the recording itself (the ABR is ~25x smaller than the noise,
    # so no truth is used). After whitening the noise lives only in the 30-2000 Hz band, so its variance per usable
    # frequency is the total variance divided by that band's share of the spectrum.
    freqs = np.fft.rfftfreq(matrix.shape[0], 1 / data.FS)
    band_share = float(((freqs >= 30) & (freqs <= 2000)).mean())
    sigma_val = np.sqrt(np.mean(v["eeg"] ** 2, axis=1)) / np.sqrt(band_share)
    sigma = np.sqrt(np.mean(t["eeg"] ** 2, axis=1)) / np.sqrt(band_share)
    train = train_waveforms(20_000, 5000)[0].astype(np.float64) * SCALE
    print(f"{args.source} {args.duration}s: {len(t['truth'])} test records, sigma_eff {sigma.mean():.4g}, "
          f"truth rms {data.rms(t['truth']):.4g} uV, test noise rms {data.rms(t['noise']):.4g}", flush=True)

    rows = {}
    def record(name, estimate, **extra):
        rmse, snr = per_record(estimate, t["truth"])
        rows[name] = {"rmse": rmse.tolist(), "snr_db": snr.tolist(), **extra}
        print(f"  {name:12s} RMSE {rmse.mean():.5f} +- {rmse.std(ddof=1) / np.sqrt(len(rmse)):.5f}  "
              f"SNR {snr.mean():6.2f} dB  {extra}", flush=True)

    record("zero", np.zeros_like(t["truth"]))
    lams = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
    lam = min(lams, key=lambda l: per_record(ridge(v, l), v["truth"])[0].mean())
    record("ridge", ridge(t, lam), lam=lam)
    record("wiener", wiener(t, sigma, train))
    for m, grid in GRIDS.items():
        t0 = time.time()
        kw = {} if m == "dps" else {"jacobian_every": args.jacobian_every}
        best = min(grid, key=lambda z: per_record(
            run(model, v["eeg"], v["matrix"], sigma_val, m, z, args.val_samples, 1, **kw).mean(1), v["truth"])[0].mean())
        est = run(model, t["eeg"], t["matrix"], sigma, m, best, args.samples, 0, **kw)
        record(m, est.mean(1), zeta=best, seconds=round(time.time() - t0))
        rows[m]["single_sample_rmse"] = per_record(est[:, 0], t["truth"])[0].tolist()
    meta = {"source": args.source, "duration_s": args.duration, "whitened": not args.no_whiten, "sigma_eff_mean": float(sigma.mean()), "band_share": band_share,
            "test_subject_index": t["subject"].tolist(), "truths_per_subject": args.truths,
            "validation_subjects": v_sub, "test_subjects": t_sub, "checkpoint": args.checkpoint,
            "test_noise_rms_uv": float(data.rms(t["noise"])), "truth_rms_uv": float(data.rms(t["truth"]))}
    Path(args.out).write_text(json.dumps({"meta": meta, "methods": rows}, indent=1))


if __name__ == "__main__":
    main()
