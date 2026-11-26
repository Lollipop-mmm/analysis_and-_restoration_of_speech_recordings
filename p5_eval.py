# -*- coding: utf-8 -*-
# ЧЕЛОВЕК 5: оценка результата (4 балла)
# Критерий 5: выравнивание, SNR до/после, ΔSNR, клиппинг, сравнение спектров, ограничения.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p1_scan import read, align, LEVELS
from p3_noise import snr_db
from p4_filter import design, apply

CLIP = 0.999  # пик выше этого уровня считаем клиппингом


def comment(d):
    """Короткий комментарий по изменению SNR."""
    if d > 1.0:
        return "фильтр помог"
    if d > 0.2:
        return "небольшое улучшение"
    if d >= -0.2:
        return "практически без изменений"
    return "фильтр ухудшил SNR"


def evaluate(items, fc):
    """Таблица экспериментов: по две строки (до и после) на каждую из 12 записей."""
    rows = []
    for it in items:
        sr, c = read(it["clean"])
        _, n = read(it["noisy"])
        _, f = read(it["filtered"])
        c1, n1, d1 = align(c, n)
        c2, f1, d2 = align(c, f)
        before, after = snr_db(c1, n1), snr_db(c2, f1)
        delta = after - before
        base = {"phrase_id": it["phrase_id"], "nominal_snr_db": it["nominal_snr_db"],
                "filter": f"Butterworth HP, порядок 4, fc={fc:.0f} Гц, sosfiltfilt"}
        for state, x, s in (("до", n1, before), ("после", f1, after)):
            rows.append({**base, "state": state, "snr_db": round(s, 2),
                         "delta_snr_db": "" if state == "до" else round(delta, 2),
                         "peak": round(float(np.max(np.abs(x))), 4),
                         "rms": round(float(np.sqrt(np.mean(x ** 2))), 5),
                         "clipping": bool(np.max(np.abs(x)) >= CLIP),
                         "comment": "" if state == "до" else comment(delta)})
    return pd.DataFrame(rows)


def sensitivity(items, cutoffs):
    """Дополнительно: как ΔSNR зависит от частоты среза. Это справочная таблица,
    параметр выбран заранее по анализу шума (Человек 3), а не по этой таблице."""
    rows = []
    for fc in cutoffs:
        for lv in LEVELS:
            ds = []
            for it in items:
                if it["nominal_snr_db"] != lv:
                    continue
                sr, c = read(it["clean"])
                _, n = read(it["noisy"])
                c1, n1, _ = align(c, n)
                ds.append(snr_db(c1, apply(n1, design(fc, sr))) - snr_db(c1, n1))
            rows.append({"cutoff_hz": fc, "nominal_snr_db": lv, "mean_delta_snr_db": round(float(np.mean(ds)), 2)})
    return pd.DataFrame(rows)


def plot_spectra(items, fc, out):
    """Спектры (Уэлч) чистой, шумной и отфильтрованной записей для 12 пар."""
    from scipy import signal
    fig, ax = plt.subplots(3, 4, figsize=(20, 11), sharex=True, sharey=True)
    for k, it in enumerate(items):
        a = ax[k // 4, k % 4]
        sr, c = read(it["clean"])
        _, n = read(it["noisy"])
        _, f = read(it["filtered"])
        m = min(len(c), len(n), len(f))
        for x, lab in ((c[:m], "чистая"), (n[:m], "шумная"), (f[:m], "после ФВЧ")):
            fr, p = signal.welch(x, sr, nperseg=512)
            a.semilogy(fr, p, label=lab, lw=1)
        a.axvline(fc, color="r", ls="--", lw=0.8)
        a.set_title(f"{it['phrase_id']}, {it['nominal_snr_db']} дБ")
        a.set_xlim(0, 4000)
        a.set_xlabel("Частота, Гц")
        a.set_ylabel("Спектральная плотность мощности, отн. ед.²/Гц")
        if k == 0:
            a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "spectra_before_after.png", dpi=100)
    plt.close(fig)


def plot_delta(tab_exp, out):
    d = tab_exp[tab_exp.state == "после"].copy()
    d["delta"] = d["delta_snr_db"].astype(float)
    plt.figure(figsize=(7, 4))
    for ph, g in d.groupby("phrase_id"):
        plt.plot(g["nominal_snr_db"], g["delta"], "o-", label=ph)
    plt.axhline(0, color="k", lw=0.8)
    plt.xlabel("Номинальный SNR папки, дБ")
    plt.ylabel("ΔSNR после фильтрации, дБ")
    plt.title("Изменение SNR после ФВЧ")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "delta_snr.png", dpi=130)
    plt.close()
