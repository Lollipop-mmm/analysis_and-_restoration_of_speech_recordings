# -*- coding: utf-8 -*-
# ЧЕЛОВЕК 1: проверка датасета (2 балла)
# Критерий 1: просканированы все 150 WAV; получены характеристики; найдены пары clean/noisy.
import re
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

LEVELS = [0, 5, 10, 15]  # номинальные SNR папок корпуса, дБ
NOISE = "car"            # вариант 03: автомобиль


def read(path):
    """Читает WAV, возвращает (частота дискретизации, сигнал float в диапазоне [-1, 1])."""
    sr, x = wavfile.read(path)
    if x.ndim == 2:  # на случай стерео: усредняем каналы (в NOIZEUS моно)
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128.0
    return sr, x.astype(float)


def phrase_id(path):
    """sp01..sp30 из имени файла (в имени чистого и шумного файла один и тот же идентификатор)."""
    m = re.search(r"sp(\d{2})", Path(path).name.lower())
    return "sp" + m.group(1) if m else None


def list_files(root):
    """Все WAV варианта: [(путь, 'clean'/'noisy', номинальный SNR или None)]."""
    root = Path(root)
    out = [(p, "clean", None) for p in sorted((root / "clean").glob("*.wav"))]
    for lv in LEVELS:
        for p in sorted((root / "noisy" / NOISE / f"{lv}dB").glob("*.wav")):
            out.append((p, "noisy", lv))
    return out


def scan(root):
    """Таблица характеристик всех файлов."""
    rows = []
    for p, kind, lv in list_files(root):
        with wave.open(str(p), "rb") as w:  # разрядность и число каналов берём из заголовка
            bits, ch = w.getsampwidth() * 8, w.getnchannels()
        sr, x = read(p)
        peak = float(np.max(np.abs(x)))
        rms = float(np.sqrt(np.mean(x ** 2)))
        rows.append({
            "file": p.name, "path": str(p), "kind": kind, "nominal_snr_db": lv,
            "phrase_id": phrase_id(p), "duration_s": round(len(x) / sr, 3),
            "sample_rate_hz": sr, "channels": ch, "bits": bits,
            "min_amp": round(float(x.min()), 5), "max_amp": round(float(x.max()), 5),
            "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
            "rms": round(rms, 5), "rms_dbfs": round(20 * np.log10(rms + 1e-12), 2),
        })
    return pd.DataFrame(rows)


def check_pairs(tab):
    """Проверяет, что каждой шумной записи соответствует чистая фраза с тем же sp01-sp30."""
    clean = set(tab.loc[tab.kind == "clean", "phrase_id"])
    noisy = tab[tab.kind == "noisy"]
    lost = sorted(set(noisy["phrase_id"]) - clean)
    print("Всего файлов:", len(tab), "| чистых:", int((tab.kind == "clean").sum()),
          "| шумных:", len(noisy))
    for lv in LEVELS:
        print(f"  {lv} дБ: {int((noisy.nominal_snr_db == lv).sum())} файлов")
    print("Шумные без чистой пары:", lost if lost else "нет")
    print("Частоты дискретизации:", sorted(tab.sample_rate_hz.unique()),
          "| каналы:", sorted(tab.channels.unique()), "| разрядность:", sorted(tab.bits.unique()))
    return len(lost) == 0


def align(clean, noisy):
    """Выравнивание пары: одинаковая длина. Сдвигов не вводим, лишний хвост обрезаем.
    Возвращает (clean, noisy, на сколько отсчётов отличались длины)."""
    n = min(len(clean), len(noisy))
    return clean[:n], noisy[:n], abs(len(clean) - len(noisy))


def pair_path(tab, phrase, level):
    """Путь к чистому и шумному файлу одной фразы и одного уровня SNR."""
    c = tab[(tab.kind == "clean") & (tab.phrase_id == phrase)].iloc[0]["path"]
    n = tab[(tab.kind == "noisy") & (tab.phrase_id == phrase) & (tab.nominal_snr_db == level)].iloc[0]["path"]
    return c, n
