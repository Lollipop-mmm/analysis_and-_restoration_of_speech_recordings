# -*- coding: utf-8 -*-
# ЧЕЛОВЕК 4: частотный фильтр и сохранение WAV (4 балла)
# Критерий 4: один частотный фильтр из scipy.signal; параметры обоснованы; 12 обработанных WAV.
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from p1_scan import read, pair_path, LEVELS

PHRASES = ["sp05", "sp15", "sp25"]  # три фразы, выбранные для подробного исследования
ORDER = 4                           # порядок фильтра Баттерворта


def design(fc, sr, order=ORDER):
    """ФВЧ Баттерворта: автомобильный шум сосредоточен в низких частотах (двигатель, дорога).
    Баттерворт выбран за максимально плоскую АЧХ в полосе пропускания: речь выше среза
    почти не искажается. Секции второго порядка (sos) устойчивы численно."""
    return signal.butter(order, fc, btype="highpass", fs=sr, output="sos")


def apply(x, sos):
    """Фильтрация вперёд и назад (sosfiltfilt): нулевой фазовый сдвиг, поэтому временная
    привязка к чистому эталону сохраняется, выравнивание для SNR не нарушается."""
    return signal.sosfiltfilt(sos, x)


def save_wav(path, x, sr):
    """Сохранение в 16 бит без изменения частоты дискретизации. Не перезаписывает оригиналы."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, np.round(np.clip(x, -1, 1) * 32767).astype(np.int16))


def run(tab, fc, out_dir):
    """Применяет фильтр к 3 фразам x 4 уровням SNR. Возвращает список записей для оценки."""
    out_dir = Path(out_dir)
    res = []
    for ph in PHRASES:
        for lv in LEVELS:
            cp, npth = pair_path(tab, ph, lv)
            sr, noisy = read(npth)
            filt = apply(noisy, design(fc, sr))
            name = f"{ph}_car_{lv}dB_hp{int(fc)}.wav"
            save_wav(out_dir / name, filt, sr)
            res.append({"phrase_id": ph, "nominal_snr_db": lv, "clean": cp, "noisy": npth,
                        "filtered": str(out_dir / name), "filtered_name": name, "sr": sr})
    return res
