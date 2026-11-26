# -*- coding: utf-8 -*-
# ЧЕЛОВЕК 3: анализ шума (4 балла)
# Критерий 3: сравнение четырёх уровней SNR, частотные области шума, пересечение речи и шума.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from p1_scan import LEVELS, read, align, phrase_id

BANDS = [(0, 300), (300, 1000), (1000, 3400), (3400, 4000)]  # Гц
FC_MIN, FC_MAX = 100, 400  # допустимые границы среза ФВЧ, Гц (см. pick_cutoff)


def snr_db(clean, test):
    """SNR = 10 log10( sum(clean^2) / sum((clean - test)^2) ), сигналы уже выровнены."""
    err = np.sum((clean - test) ** 2)
    return 10 * np.log10(np.sum(clean ** 2) / (err + 1e-20))


def psd(x, sr):
    """Оценка спектральной плотности мощности (Уэлч)."""
    return signal.welch(x, sr, nperseg=512)


def measure_all(tab):
    """Для всех 120 шумных записей: шум = noisy - clean, измеренный SNR, средние PSD по уровням."""
    clean_files = {r.phrase_id: r.path for r in tab[tab.kind == "clean"].itertuples()}
    rows, noise_psd, speech_psd = [], {lv: [] for lv in LEVELS}, []
    seen = set()
    for r in tab[tab.kind == "noisy"].itertuples():
        sr, c = read(clean_files[r.phrase_id])
        _, n = read(r.path)
        c, n, diff = align(c, n)
        noise = n - c
        f, p_noise = psd(noise, sr)
        noise_psd[r.nominal_snr_db].append(p_noise)
        if r.phrase_id not in seen:  # речь считаем один раз на фразу
            seen.add(r.phrase_id)
            speech_psd.append(psd(c, sr)[1])
        tot = p_noise.sum()
        row = {"file": r.file, "phrase_id": r.phrase_id, "nominal_snr_db": r.nominal_snr_db,
               "measured_snr_db": round(snr_db(c, n), 2), "len_diff_samples": diff,
               "noise_rms": round(float(np.sqrt(np.mean(noise ** 2))), 5)}
        for lo, hi in BANDS:
            m = (f >= lo) & (f < hi)
            row[f"noise_share_{lo}_{hi}Hz_pct"] = round(100 * p_noise[m].sum() / tot, 1)
        rows.append(row)
    mean_noise = {lv: np.mean(v, axis=0) for lv, v in noise_psd.items()}
    return pd.DataFrame(rows), f, mean_noise, np.mean(speech_psd, axis=0)


def crossing(f, noise, speech):
    """Верхняя частота (в диапазоне 50-1000 Гц), где шум ещё мощнее речи."""
    m = (f >= 50) & (f <= 1000) & (noise >= speech)
    return float(f[m].max()) if m.any() else 0.0


def pick_cutoff(f, mean_noise, speech):
    """Частота среза ФВЧ: медиана частот пересечения 'шум = речь' по четырём уровням SNR.
    Ограничиваем диапазоном [FC_MIN, FC_MAX]: ниже ~100 Гц речи почти нет, а выше ~400 Гц
    начинается первая форманта, срез там вредил бы разборчивости."""
    cross = {lv: crossing(f, mean_noise[lv], speech) for lv in LEVELS}
    raw = float(np.median(list(cross.values())))
    fc = float(np.clip(round(raw / 25) * 25, FC_MIN, FC_MAX))
    return fc, cross, raw


def plots(f, mean_noise, speech, meas, fc, out):
    plt.figure(figsize=(8, 4.5))
    plt.semilogy(f, speech, "k", lw=2, label="речь (чистые записи)")
    for lv in LEVELS:
        plt.semilogy(f, mean_noise[lv], label=f"шум, папка {lv} дБ")
    plt.axvline(fc, color="r", ls="--", label=f"частота среза {fc:.0f} Гц")
    plt.xlim(0, 4000)
    plt.xlabel("Частота, Гц")
    plt.ylabel("Спектральная плотность мощности, отн. ед.²/Гц")
    plt.title("Речь и шум по уровням SNR")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "noise_vs_speech_psd.png", dpi=130)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.boxplot([meas[meas.nominal_snr_db == lv]["measured_snr_db"] for lv in LEVELS])
    plt.xticks(range(1, 5), [f"{lv}" for lv in LEVELS])
    plt.plot(range(1, 5), LEVELS, "r--o", label="номинал папки")
    plt.xlabel("Номинальный SNR папки, дБ")
    plt.ylabel("Измеренный SNR, дБ")
    plt.title("Измеренный SNR по 30 фразам")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "measured_snr_by_level.png", dpi=130)
    plt.close()
