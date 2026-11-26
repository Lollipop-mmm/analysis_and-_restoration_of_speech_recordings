import base64
from pathlib import Path
import pandas as pd

RES = Path("results")
DATA = Path("dataset")

def to_b64(path, mime):
    b = Path(path).read_bytes()
    return f"data:{mime};base64,{base64.b64encode(b).decode('ascii')}"

# Читаем вывод
conclusion = (RES / "ВЫВОД.txt").read_text(encoding="utf-8")

# Графики с описаниями
plots_info = [
    ("overview_sp05.png", "Фраза sp05: Осциллограмма, спектр (FFT) и спектрограмма", 
     "Сравнение чистого сигнала и 4 уровней автомобильного шума (0, 5, 10, 15 дБ) в единых масштабах."),
    ("overview_sp15.png", "Фраза sp15: Осциллограмма, спектр (FFT) и спектрограмма", 
     "Визуализация временной и частотной структуры сигнала sp15 при разной зашумлённости."),
    ("overview_sp25.png", "Фраза sp25: Осциллограмма, спектр (FFT) и спектрограмма", 
     "Сравнение чистой и зашумлённых версий фразы sp25."),
    ("noise_vs_speech_psd.png", "Спектральная плотность мощности (PSD): речь против шума", 
     "Красная пунктирная линия (400 Гц) показывает выбранную частоту среза ФВЧ Баттерворта."),
    ("measured_snr_by_level.png", "Номинальный vs измеренный SNR (по 30 фразам)", 
     "Распределение реального отношения сигнал/шум по всем записям корпуса."),
    ("spectra_before_after.png", "Спектры до и после фильтрации (12 записей)", 
     "Видно подавление низких частот ниже 400 Гц после применения ФВЧ."),
    ("delta_snr.png", "Изменение SNR (ΔSNR) после фильтрации", 
     "При сильном шуме (0 дБ) фильтр даёт небольшой плюс, но при 10–15 дБ вырезает полезный сигнал речи.")
]

plots_html = ""
for fname, title, desc in plots_info:
    p = RES / "plots" / fname
    if p.exists():
        src = to_b64(p, "image/png")
        plots_html += f"""
        <div class="card">
            <h3>{title}</h3>
            <p class="desc">{desc}</p>
            <img src="{src}" alt="{title}">
        </div>
        """

# Аудиоплееры для сравнения (возьмем sp05 и sp15 на 0 дБ и 10 дБ)
audio_pairs = [
    ("sp05", 0), ("sp05", 10),
    ("sp15", 0), ("sp15", 10),
    ("sp25", 0), ("sp25", 10)
]

audio_html = ""
for ph, lv in audio_pairs:
    clean_p = DATA / "clean" / f"{ph}.wav"
    noisy_p = DATA / "noisy" / "car" / f"{lv}dB" / f"{ph}_car_sn{lv}.wav"
    filt_p = RES / "filtered" / f"{ph}_car_{lv}dB_hp400.wav"
    if clean_p.exists() and noisy_p.exists() and filt_p.exists():
        audio_html += f"""
        <div class="audio-row">
            <strong>Фраза {ph} ({lv} дБ):</strong>
            <div><span>Чистая:</span><audio controls src="{to_b64(clean_p, 'audio/wav')}"></audio></div>
            <div><span>С шумом:</span><audio controls src="{to_b64(noisy_p, 'audio/wav')}"></audio></div>
            <div><span>После ФВЧ:</span><audio controls src="{to_b64(filt_p, 'audio/wav')}"></audio></div>
        </div>
        """

# Таблица экспериментов
exp_df = pd.read_csv(RES / "experiments_table.csv")
table_html = exp_df.to_html(index=False, classes="styled-table")

html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>ЛР №3 — Анализ и фильтрация речи (NOIZEUS, Автомобиль)</title>
<style>
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #f4f6f9; color: #222; margin: 0; padding: 20px; line-height: 1.6; }}
    .container {{ max-width: 1100px; margin: 0 auto; }}
    header {{ background: #1e293b; color: #fff; padding: 30px; border-radius: 12px; margin-bottom: 25px; }}
    header h1 {{ margin: 0 0 10px 0; font-size: 24px; }}
    header p {{ margin: 0; color: #cbd5e1; }}
    .card {{ background: #fff; padding: 25px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 25px; }}
    h2 {{ border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; color: #0f172a; margin-top: 0; }}
    h3 {{ margin-top: 0; color: #1e293b; }}
    .desc {{ color: #475569; font-size: 14px; margin-bottom: 15px; }}
    img {{ max-width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
    pre {{ background: #f8fafc; padding: 15px; border-radius: 8px; white-space: pre-wrap; font-family: inherit; border-left: 4px solid #3b82f6; }}
    .audio-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 15px; padding: 12px; background: #f8fafc; border-radius: 8px; margin-bottom: 10px; }}
    .audio-row div {{ display: flex; flex-direction: column; font-size: 12px; color: #475569; }}
    audio {{ height: 32px; width: 220px; }}
    .styled-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    .styled-table th, .styled-table td {{ padding: 8px 10px; border: 1px solid #e2e8f0; text-align: left; }}
    .styled-table th {{ background: #f1f5f9; }}
</style>
</head>
<body>
<div class="container">
    <header>
        <h1>Лабораторная работа №3: Исследование и восстановление речевых записей</h1>
        <p>Корпус NOIZEUS • Вариант 03: Автомобильный шум (car) • Фильтр Баттерворта (ФВЧ, fc = 400 Гц)</p>
    </header>

    <div class="card">
        <h2>1. Текстовый вывод по работе</h2>
        <pre>{conclusion}</pre>
    </div>

    <div class="card">
        <h2>2. Прослушивание: сравнение записей «До» и «После»</h2>
        <p class="desc">Нажмите Play, чтобы сравнить чистый эталон, зашумлённую запись и результат работы фильтра высоких частот.</p>
        {audio_html}
    </div>

    <h2>3. Графики и спектральный анализ</h2>
    {plots_html}

    <div class="card">
        <h2>4. Сводная таблица экспериментов</h2>
        <div style="overflow-x:auto;">{table_html}</div>
    </div>
</div>
</body>
</html>
"""

Path("report.html").write_text(html, encoding="utf-8")
print("Готово! Создан файл report.html")
