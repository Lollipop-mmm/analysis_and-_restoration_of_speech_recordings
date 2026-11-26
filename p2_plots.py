# -*- coding: utf-8 -*-
# ЧЕЛОВЕК 2: графики и спектральный анализ (4 балла)
# Критерий 2: waveform, FFT, спектрограмма; подписи осей с единицами; сопоставимые масштабы.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from p1_scan import LEVELS, read, align, pair_path

FMAX = 4000  # для fs = 8 кГц верхняя граница без алиасинга


def spectrum_db(x, sr):
    """Спектр FFT (окно Ханна), дБ относительно полной шкалы."""
    w = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * w)) / (w.sum() / 2)
    return np.fft.rfftfreq(len(x), 1 / sr), 20 * np.log10(mag + 1e-10)


def spec_db(x, sr):
    """Спектрограмма (STFT), дБ."""
    f, t, s = signal.spectrogram(x, sr, nperseg=256, noverlap=192)
    return f, t, 10 * np.log10(s + 1e-12)


def overview(tab, phrase, out):
    """Рисунок для одной фразы: 3 строки (волна, FFT, спектрограмма) x 5 столбцов (чистая, 0/5/10/15 дБ).
    Масштабы осей общие для всех столбцов, чтобы 0 и 15 дБ можно было честно сравнить."""
    sigs, names = [], []
    for lv in [None] + LEVELS:
        if lv is None:
            c, _ = pair_path(tab, phrase, LEVELS[0])
            sr, x = read(c)
            names.append("чистая запись")
        else:
            c, n = pair_path(tab, phrase, lv)
            sr, x = read(n)
            names.append(f"шум {lv} дБ")
        sigs.append(x)
    n = min(len(s) for s in sigs)
    sigs = [s[:n] for s in sigs]
    amp = max(np.max(np.abs(s)) for s in sigs) * 1.05
    sp = [spectrum_db(s, sr) for s in sigs]
    st = [spec_db(s, sr) for s in sigs]
    lo = min(s[2].min() for s in st)
    hi = max(s[2].max() for s in st)
    lo = max(lo, hi - 90)  # общий диапазон цвета

    fig, ax = plt.subplots(3, 5, figsize=(22, 10))
    t = np.arange(n) / sr
    for j in range(5):
        ax[0, j].plot(t, sigs[j], lw=0.5)
        ax[0, j].set_ylim(-amp, amp)
        ax[0, j].set_title(f"{phrase}: {names[j]}")
        ax[0, j].set_xlabel("Время, с")
        ax[0, j].set_ylabel("Амплитуда, отн. полной шкалы")
        f, db = sp[j]
        ax[1, j].plot(f, db, lw=0.5)
        ax[1, j].set_xlim(0, FMAX)
        ax[1, j].set_ylim(-120, 0)
        ax[1, j].set_xlabel("Частота, Гц")
        ax[1, j].set_ylabel("Уровень спектра, дБ")
        f2, t2, s2 = st[j]
        im = ax[2, j].pcolormesh(t2, f2, s2, vmin=lo, vmax=hi, shading="auto")
        ax[2, j].set_ylim(0, FMAX)
        ax[2, j].set_xlabel("Время, с")
        ax[2, j].set_ylabel("Частота, Гц")
    fig.colorbar(im, ax=ax[2, :], label="Плотность мощности, дБ")
    fig.suptitle(f"Фраза {phrase}: waveform, FFT и спектрограмма (общие шкалы)", fontsize=14)
    fig.savefig(out / f"overview_{phrase}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
