# -*- coding: utf-8 -*-
# ЧЕЛОВЕК 6: запуск, сохранение результатов, вывод (2 балла)
# Критерий 6: программа запускается на скачанных данных, результаты сохранены, выводы понятны.
"""
Лабораторная работа №3. Исследование и восстановление речевых записей (NOIZEUS, вариант 03 «Автомобиль»).

Запуск (после python download_dataset.py):
    python p6_main.py <папка dataset> [-o папка_результатов]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from p1_scan import LEVELS, scan, check_pairs
from p2_plots import overview
from p3_noise import measure_all, pick_cutoff, plots, BANDS
from p4_filter import PHRASES, run
from p5_eval import evaluate, sensitivity, plot_spectra, plot_delta

CUTS = [100, 200, 300, 400, 500, 800]  # для справочной таблицы чувствительности


def write_conclusion(out, tab, meas, cross, raw, fc, exp, sens):
    """Вывод: числа берутся из измерений, формулировки зависят от знака результата."""
    n_ok = len(tab)
    lines = [f"ЛР3. Вывод (вариант 03, автомобильный шум; фразы {', '.join(PHRASES)})", ""]
    lines.append(f"1. Данные. Проверено {n_ok} WAV: {int((tab.kind == 'clean').sum())} чистых и "
                 f"{int((tab.kind == 'noisy').sum())} шумных. Частота дискретизации: "
                 f"{', '.join(str(x) for x in sorted(tab.sample_rate_hz.unique()))} Гц.")
    lines.append("")
    lines.append("2. Уровень шума (измеренный SNR по всем 30 фразам, среднее):")
    for lv in LEVELS:
        v = meas[meas.nominal_snr_db == lv]["measured_snr_db"]
        lines.append(f"   папка {lv} дБ -> измерено {v.mean():.1f} дБ (разброс {v.min():.1f}...{v.max():.1f}).")
    lines.append("   Номинальные названия папок и измеренные значения могут различаться: измерение "
                 "идёт по полной записи по формуле из методички, под название папки не подгонялось.")
    lines.append("")
    lines.append("3. Частотные области шума (средняя доля мощности шума, %):")
    for lo, hi in BANDS:
        col = f"noise_share_{lo}_{hi}Hz_pct"
        lines.append(f"   {lo}-{hi} Гц: {meas[col].mean():.1f}%")
    top = max(BANDS, key=lambda b: meas[f"noise_share_{b[0]}_{b[1]}Hz_pct"].mean())
    lines.append(f"   Больше всего шума в полосе {top[0]}-{top[1]} Гц.")
    lines.append("   Частота, ниже которой шум мощнее речи (по уровням): " +
                 ", ".join(f"{lv} дБ - {cross[lv]:.0f} Гц" for lv in LEVELS) + ".")
    lines.append("   Речь и шум пересекаются в области нижних формант и основного тона, поэтому "
                 "полностью развести их фильтром нельзя: ниже среза пропадает и часть речи.")
    lines.append("")
    lines.append(f"4. Фильтр. ФВЧ Баттерворта 4-го порядка, fc = {fc:.0f} Гц (медиана пересечений "
                 f"{raw:.0f} Гц, ограничена диапазоном 100-400 Гц), sosfiltfilt без фазового сдвига. "
                 "Выбран потому, что шум сосредоточен в низких частотах, а ФВЧ их подавляет, не трогая полосу речи выше среза.")
    lines.append("")
    aft = exp[exp.state == "после"].copy()
    aft["d"] = aft["delta_snr_db"].astype(float)
    lines.append("5. Результат (ΔSNR, дБ; среднее по 3 фразам):")
    for lv in LEVELS:
        lines.append(f"   {lv} дБ: {aft[aft.nominal_snr_db == lv]['d'].mean():+.2f}")
    better, worse = int((aft.d > 0.2).sum()), int((aft.d < -0.2).sum())
    lines.append(f"   Улучшение (ΔSNR > 0,2 дБ): {better} из {len(aft)}; ухудшение (< -0,2 дБ): {worse}.")
    clip = int(exp["clipping"].sum())
    lines.append("   Клиппинг: " + ("не обнаружен." if clip == 0 else f"обнаружен в {clip} записях."))
    m = aft.groupby("nominal_snr_db")["d"].mean()
    if m.loc[LEVELS[0]] > m.loc[LEVELS[-1]]:
        lines.append("   Чем сильнее шум (меньше SNR), тем заметнее выигрыш от ФВЧ: низкочастотной помехи больше.")
    else:
        lines.append("   Выигрыш от ФВЧ не растёт с усилением шума: основная часть ошибки лежит выше частоты среза.")
    if worse:
        lines.append("   Где фильтр ухудшил SNR, он вырезал низкочастотную часть самой речи, а шума ниже среза было мало.")
    lines.append("   Ограничение: ФВЧ не убирает шум в полосе речи (выше среза), поэтому даже в лучшем случае "
                 "восстановление частичное.")
    lines.append("")
    lines.append("6. Чувствительность к частоте среза (справочно, на тех же 12 записях, средний ΔSNR, дБ):")
    pv = sens.pivot(index="cutoff_hz", columns="nominal_snr_db", values="mean_delta_snr_db")
    lines.append("   fc, Гц | " + " | ".join(f"{lv} дБ" for lv in LEVELS))
    for fcv, r in pv.iterrows():
        lines.append(f"   {fcv:>6} | " + " | ".join(f"{r[lv]:+.2f}" for lv in LEVELS))
    lines.append("")
    lines.append("7. Прослушивание обработанных WAV команда выполняет вручную и дописывает впечатления сюда.")
    (out / "ВЫВОД.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="папка dataset, созданная download_dataset.py")
    ap.add_argument("-o", "--out", default="results", help="папка результатов")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    tab = scan(a.dataset)                                  # Человек 1
    tab.to_csv(out / "files_table.csv", index=False, encoding="utf-8-sig")
    if not check_pairs(tab):
        print("Внимание: есть шумные записи без чистой пары")

    for ph in PHRASES:                                     # Человек 2
        overview(tab, ph, out / "plots")

    meas, f, mean_noise, speech = measure_all(tab)         # Человек 3
    meas.to_csv(out / "noise_snr_all120.csv", index=False, encoding="utf-8-sig")
    fc, cross, raw = pick_cutoff(f, mean_noise, speech)
    plots(f, mean_noise, speech, meas, fc, out / "plots")
    print("Частота среза:", fc, "Гц; пересечения по уровням:", cross)

    items = run(tab, fc, out / "filtered")                 # Человек 4

    exp = evaluate(items, fc)                              # Человек 5
    exp.to_csv(out / "experiments_table.csv", index=False, encoding="utf-8-sig")
    sens = sensitivity(items, CUTS)
    sens.to_csv(out / "sensitivity.csv", index=False, encoding="utf-8-sig")
    plot_spectra(items, fc, out / "plots")
    plot_delta(exp, out / "plots")
    print(exp.to_string(index=False))

    write_conclusion(out, tab, meas, cross, raw, fc, exp, sens)  # Человек 6
    print("Готово:", out.resolve())


if __name__ == "__main__":
    main()
