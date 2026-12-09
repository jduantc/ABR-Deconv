"""Generate isolated and repeated 4-kHz pip responses with ZBC and Verhulst CN/IC."""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from pyzbc2014 import sim_ihc_zbc2014, sim_anrate_zbc2014

sys.path.insert(0, '/mnt/sde2/cs163/tools/Verhulstetal2018Model')
import ic_cn2018 as brainstem

OUT = Path(__file__).resolve().parents[1] / 'results/eeg_method_comparison'
FS = 100000
N = 5000  # 500 ms after downsampling
lead = 1000  # 100 ms settling time at 10 kHz
pip = np.sin(2*np.pi*4000*np.arange(100)/FS) * np.hanning(100)
pip *= 20e-6 * 10**(65/20) / np.sqrt(np.mean(pip**2))


def response(positions):
    x = np.zeros((N+lead)*10)
    for position in positions:
        start = (lead+position)*10
        x[start:start+len(pip)] += pip
    rates = []
    for cf in np.geomspace(500, 14000, 25):
        ihc = sim_ihc_zbc2014(x, cf=cf, fs=FS, species='human')
        rate = sim_anrate_zbc2014(ihc, cf=cf, fs=FS, fibertype='hsr',
                                  powerlaw='approx', noisetype='none')
        rates.append(resample_poly(rate, 1, 5))
    high = np.stack(rates, axis=1)
    cn, an = brainstem.cochlearNuclei(high, high, high, 13, 0, 0, 20000)
    ic = brainstem.inferiorColliculus(cn, 20000)
    trace = (brainstem.M1*an + brainstem.M3*cn + brainstem.M5*ic).sum(axis=1)
    return resample_poly(trace, 1, 2)[lead:lead+N]


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    silence = response([])
    isolated = (response([1000])-silence)[950:1206]
    gain = .1 / np.max(np.abs(isolated))
    ys, trains = [], []
    for seed in range(12):
        rng = np.random.default_rng(128+seed)
        positions = np.cumsum(rng.integers(65, 155, 80))
        positions = positions[(positions >= 205) & (positions < N-256)]
        train = np.zeros(N)
        train[positions] = 1
        trains.append(train)
        ys.append((response(positions)-silence)*gain)
    np.savez_compressed(OUT/'physiology.npz', truth=isolated*gain, noiseless=ys,
                        pulses=trains, gain=gain)
