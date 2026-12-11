#!/usr/bin/env python3
"""Render REPORT_RU.md from results/*.csv and validation.json."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def read(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


cap = read("decision_capture.csv")
dec = read("decomposition.csv")
pla = read("placebo.csv")
tr = read("transfer_capture.csv")
gen = read("generator_slices.csv")
rl = read("review_load.csv")
val = json.load(open(RES / "validation.json"))

BUD = ("0.1", "0.2", "0.4")
METR = ("minicheck", "alignscore", "factcg")


def cell_prec(corpus, base, metric, b):
    r = [x for x in cap if x["corpus"] == corpus and x["baseline"] == base
         and x["arm"] == metric and x["budget"] == b][0]
    pb = 100 * float(r["precision_baseline"])
    pa = 100 * float(r["precision_augmented"])
    dp = 100 * float(r["delta_precision"])
    return f"{pb:.0f}→{pa:.0f} ({dp:+.0f})"


def cell_cap(corpus, base, metric, b):
    r = [x for x in cap if x["corpus"] == corpus and x["baseline"] == base
         and x["arm"] == metric and x["budget"] == b][0]
    d = 100 * float(r["delta"])
    lo = 100 * float(r["delta_lo"])
    hi = 100 * float(r["delta_hi"])
    return f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]"


def table_precision(base):
    lines = ["| Корпус | Метрика | 10 % бюджета | 20 % бюджета | 40 % бюджета |",
             "|---|---|---|---|---|"]
    for c in ("xlsum", "wikilingua"):
        for m in METR:
            lines.append(f"| {c} | {m} | " + " | ".join(cell_prec(c, base, m, b) for b in BUD) + " |")
    return "\n".join(lines)


def table_capture(base):
    lines = ["| Корпус | Метрика | 10 % | 20 % | 40 % |",
             "|---|---|---|---|---|"]
    for c in ("xlsum", "wikilingua"):
        for m in METR:
            lines.append(f"| {c} | {m} | " + " | ".join(cell_cap(c, base, m, b) for b in BUD) + " |")
    return "\n".join(lines)


def table_decomp():
    base_brier = {(r["corpus"], r["baseline"]): float(r["brier"])
                  for r in dec if r["arm"] == "baseline"}
    lines = ["| Корпус | База | Метрика | ΔLL | Δкалибровка | Δrefinement | ΔBrier | Δreliability | Δresolution |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in dec:
        if r["arm"] == "baseline":
            continue
        db = float(r["brier"]) - base_brier[(r["corpus"], r["baseline"])]
        lines.append(
            f"| {r['corpus']} | {r['baseline']} | {r['arm']} | {float(r['logloss_gain']):+.4f} | "
            f"{float(r['d_calibration']):+.4f} | {float(r['d_refinement']):+.4f} | "
            f"{db:+.4f} | {float(r['d_reliability']):+.4f} | {float(r['d_resolution']):+.4f} |")
    return "\n".join(lines)


def table_placebo():
    lines = ["| Корпус | Плечо | ΔLL (набл.) | null, глобальная перестановка | null, перестановка внутри семейства | null, перестановка + Platt | cap@20 % (набл.) | null cap@20 %, семейства |",
             "|---|---|---|---|---|---|---|---|"]
    for r in pla:
        lines.append(
            f"| {r['corpus']} | {r['arm']} | {float(r['observed_ll_gain']):+.4f} | "
            f"[{float(r['global_null_ll_lo']):+.3f}, {float(r['global_null_ll_hi']):+.3f}] | "
            f"[{float(r['family_null_ll_lo']):+.3f}, {float(r['family_null_ll_hi']):+.3f}] | "
            f"[{float(r['recal_null_ll_lo']):+.3f}, {float(r['recal_null_ll_hi']):+.3f}] | "
            f"{100*float(r['obs_cap_20']):+.1f} п.п. | "
            f"[{100*float(r['family_null_cap_lo_20']):+.1f}, {100*float(r['family_null_cap_hi_20']):+.1f}] |")
    return "\n".join(lines)


def table_review_load():
    lines = ["| Корпус | База | Метрика | База: нагрузка | С метрикой | Δ, п.п. [95 % CI] |",
             "|---|---|---|---|---|---|"]
    for r in rl:
        lines.append(
            f"| {r['corpus']} | {r['baseline']} | {r['arm']} | "
            f"{100*float(r['load_baseline']):.1f} % | {100*float(r['load_augmented']):.1f} % | "
            f"{100*float(r['delta']):+.1f} [{100*float(r['delta_lo']):+.1f},{100*float(r['delta_hi']):+.1f}] |")
    return "\n".join(lines)


def table_transfer():
    lines = ["| Обучение → цель | Метрика | log loss | AUC | precision@20 % | Δcapture@20 %, п.п. [95 % CI] |",
             "|---|---|---|---|---|---|"]
    for t in tr:
        if t["regime"] != "transfer" or abs(float(t["budget"]) - 0.2) > 1e-9:
            continue
        lines.append(
            f"| {t['train']} → {t['target']} | {t['arm']} | "
            f"{float(t['logloss_base']):.3f}→{float(t['logloss_aug']):.3f} | "
            f"{float(t['auc_base']):.3f}→{float(t['auc_aug']):.3f} | "
            f"{100*float(t['precision_baseline']):.0f}→{100*float(t['precision_augmented']):.0f} | "
            f"{100*float(t['delta']):+.1f} [{100*float(t['delta_lo']):+.1f},{100*float(t['delta_hi']):+.1f}] |")
    return "\n".join(lines)


def generator_summary():
    import collections
    out = []
    for base in ("numeric", "modernbert"):
        vals = [100 * float(r["delta_capture_20"]) for r in gen if r["baseline"] == base]
        out.append((base, min(vals), max(vals)))
    return out


head = f"""# A19 · decision-capture, декомпозиция log-loss и плацебо · 10 декабря 2026

Ответ на вопрос «годится ли это в основной текст» с числами, а не с оценкой. Все расчёты — на
**залоченных** тестовых предсказаниях A19 (lock 19.10, `predictions_sha256`
`40fba1ab…b6e6b4`, `joined_sha256` `d7917c53…`), без новых прогонов метрик. Воспроизведение
исходных чисел статьи проверено: Δlog-loss по Table 1 совпадают до 4-го знака (0,0250 / 0,0288 /
0,0359 / 0,0317 / 0,0681 / 0,0596), абсолютные потери ModernBERT-плеча совпадают с Table 2
(0,6236 / 0,6045 / 0,5995 / 0,5991 на XLSum; 0,6143 / 0,5967 / 0,5686 / 0,5809 на WikiLingua).

Выборка: 1 218 XLSum + 1 243 WikiLingua записей (336/332 семейства), доля неподтверждённых
резюме 40,4 % и 42,0 %. Бюджеты ревью 5/10/20/30/40 %; ранжирование по риску «резюме не
подтверждено» (1 − p); интервалы — 1 000 бутстрепов по семействам источника.

## 1. Decision-capture: доля неподтверждённых среди просмотренных

В скобках — прирост в п.п. той же величины. Это precision@бюджет: при 20 % ревью
просматривается 244 (XLSum) / 249 (WikiLingua) резюме.

Формально это **risk–coverage curve** из selective prediction (Geifman & El-Yaniv 2017;
Ren et al. 2023 — selective generation): в статье её надо назвать так и сослаться, иначе
выглядит как самодельная метрика.

### Числовая база (18 признаков)

{table_precision('numeric')}

### ModernBERT-стек (числовые + лексические + обученный энкодер)

{table_precision('modernbert')}

### Прирост перехвата (capture), п.п. [95 % интервал по семействам], числовая база

{table_capture('numeric')}

### Прирост перехвата (capture), п.п. [95 % интервал по семействам], ModernBERT

{table_capture('modernbert')}

### Сколько ревью нужно, чтобы поймать половину ошибок

Обратная кривая: доля корпуса, которую надо просмотреть, чтобы перехватить 50 % неподтверждённых
резюме (интерполяция по сетке 1–95 %, интервалы — 500 бутстрепов по семействам).

{table_review_load()}

## 2. Куда уходит выигрыш log-loss

Разложение Кулла–Флаха по 10 квантильным бинам: ΔLL = Δкалибровка + Δrefinement.
Знаки: Δкалибровка > 0 — хуже калибровка; Δrefinement < 0 — лучше сортировка (ниже условная
энтропия); Δreliability < 0 и Δresolution > 0 — лучше по Brier; ΔBrier < 0 — лучше.
Разложение — описательное (точечные оценки); интервалы по семействам есть у ΔLL и у capture.

{table_decomp()}

## 3. Плацебо с перестановкой

Глобальная перестановка: перемешиваются предсказания, сохраняется маргинальное распределение
оценок. Перестановка внутри семейства: перемешивание только между кандидатами одного источника.
Перестановка + Platt: к перемешанной оценке подгоняется монотонная калибровка (наилучший прогноз
без пер-кандидатной информации). Наблюдаемый выигрыш должен выходить за все три null.

{table_placebo()}

## 4. Перенос: тот же decision leg

Те же залоченные предсказания содержат оба направления переноса (голова, обученная на одном корпусе,
применённая к другому). В статье асимметрия переноса уже описана в Results (AlignScore
WikiLingua→XLSum: 0,6904→0,7364); здесь — что при этом происходит с решением. Бюджет 20 %.

{table_transfer()}

Главное здесь — не «перенос тоже помогает», а **расхождение знаков**: у AlignScore
WikiLingua→XLSum log-loss ухудшается (0,690→0,736), а AUC растёт (0,603→0,679) и precision@20 —
на 5 п.п. (55→60), хотя интервал перехвата включает ноль (+2,2 [−0,6;+5,8]). Это обратная
сторона той же медали: если смотреть только на потери, перенос «вреден»; если на сортировку —
он полезен точечно. Ровно поэтому в статье нужны и абсолютные потери, и решение, а не одна
цифра.

## 5. Гетерогенность по генераторам

Разрез по 8 генераторам SEAHORSE (по ≈160 кандидатов на генератор). Точечные Δcapture@20 лежат в
−12…+14 п.п. для числовой базы и −8…+9 п.п. для ModernBERT; при таком n это шум, поэтому разрез
годится как robustness-таблица в SI, а не как утверждение в основном тексте. Показательный
случай: на WikiLingua числовая база в среднем по трём метрикам даёт +7,6 п.п. у finetuned и
−1,3/−4,5 у 1shot/t5_xxl — эффект не равномерен по генераторам.

## 6. Вердикт: годится ли в основной текст

**Да — как подраздел, а не как новый главный результат.** Причины:

1. Закрывает самую слабую ногу титула («intended decision»). Сейчас решение опирается на
   TreatFact (7 семейств, один бюджет); здесь та же проверка на основной популяции и на двух
   базах. При 20 % бюджета числовая база + FactCG на XLSum: 59 → 71 % неподтверждённых среди
   просмотренных (+12 п.п.); WikiLingua + AlignScore: 65 → 75 % (+10 п.п.), а нагрузка ревью
   для перехвата половины ошибок падает с 37,4 % до 29,5 % (−7,9 п.п. [−11,0;−4,7]).
2. Даёт ту самую фразу «significant but useless» на первичных данных: против ModernBERT
   log-loss улучшается, и интервалы по семействам не включают ноль (0,018–0,046 ната), а
   перехват при 10–20 % растёт всего на
   0–3 п.п. (precision — на 0–7 п.п.), и 11 из 12 интервалов на 10–20 % включают ноль.
   Верхняя граница Δcapture@20 — +4,4/+4,9 п.п., то есть выигрыш выше ~5 п.п. исключён.
   Статья может утверждать не «метрики бесполезны», а «улучшение потерь не транслируется
   в решение автоматически» — с числом.
3. Объясняет механизм: выигрыш почти весь идёт в разрешение (Δrefinement −0,017…−0,069,
   Δreliability ≈ 0), то есть метрики улучшают сортировку, а не калибровку. Это ровно то,
   что нужно для triage, и ровно то, почему capture растёт, а не «вероятности стали честнее».
4. Перенос добавляет сильный аргумент в пользу «обеих метрик сразу»: в одном плече
   (AlignScore, WikiLingua→XLSum) log-loss ухудшается, а AUC и precision@20 точечно растут —
   вердикт меняет знак в зависимости от того, что назвать целью (интервал перехвата там
   включает ноль, поэтому это фраза для Discussion, а не для абстракта).
5. Плацебо закрывает возражение «любая дополнительная фича сдвигает маргинал»: наблюдается
   за пределами всех трёх null, включая перестановку внутри семейства (cap@20 % +1,7…+5,9 п.п.
   против null от −7,6 до −0,5 п.п.).

**Формулировки для текста.** Подраздел ставить после «External checks on transfer and review
decisions», до Discussion; рисунок — две панели (числовая база / ModernBERT), x — бюджет
5–40 %, y — доля неподтверждённых среди просмотренных, четыре линии (база + три метрики), с
полосами по семействам. В абстракт — одно предложение: «At a 20 % review budget the metric
raises the share of unsupported summaries among reviewed items from 59 % to 71 % against numeric
cues, but the gain shrinks to 4–7 points and is often indistinguishable from zero against a
task-trained encoder.» В limitations — тот же статус, что у остальных внешних проверок:
post-exposure, exploratory.

Перенос — одна фраза в Discussion («the loss can worsen while discrimination improves under
transfer») плюс таблица в SI; отдельный подраздел ему не нужен. Гетерогенность по генераторам —
только SI.

Черновик рисунка для основной вставки — `figure_capture.png` (2×2: корпус × база, precision по
бюджетам 5–40 %).

**Чего не делать.** Не выносить в заголовок и не подавать как «метрика помогает решать»:
абсолютное качество triage скромное (65–70 % точности на 10–20 % бюджета), и на сильной базе
эффект в основном исчезает. Иначе рецензент поймает ровно на этом.

## 7. Ограничения и как они записаны

- Анализ post-exposure: TEST-метки уже открыты, поэтому это exploratory, как TreatFact и
  FactPICO. В тексте так и назвать.
- ModernBERT-плечо — отдельный залоченный прогон (strong controls, 2–6.11, свои prediction
  locks). В Methods нужно назвать оба лока и их хеши; это не новый эксперимент, а два
  зафиксированных набора предсказаний.
- Шум: интервалы по семействам шириной ≈5–6 п.п. на 20 %; часть ячеек включает ноль — так и
  писать, не округлять «в пользу метрики».
- Бюджет определён как глобальная доля кандидатов в корпусе; при переносе на другую политику
  ревью (по семействам, по документам) числа изменятся — это ограничение формулировки, не
  ошибка. Precision@бюджет предполагает равную стоимость одного просмотра; при неравной
  стоимости кривые сдвинутся.

## 8. Файлы

- `analysis.py` — детерминированный расчёт (seed 20261210), входы в `evidence/`.
- `results/decision_capture.csv` — 60 строк: корпус × база × метрика × бюджет, capture,
  precision, Δ и интервалы.
- `results/decomposition.csv` — LL, калибровка, разрешение, Brier, reliability, resolution.
- `results/placebo.csv` — наблюдаемое и три null-распределения.
- `results/validation.json` — лок, счётчики, воспроизведение Table 1/2.
- `results/transfer_capture.csv` — 60 строк: train→target × метрика × бюджет, LL/AUC/precision/capture.
- `results/generator_slices.csv` — 96 строк: корпус × база × метрика × генератор, Δcapture@20.
- `transfer.py` — расчёт переноса и разрезов по генераторам.
- `figure_capture.png` — черновик рисунка (2×2: корпус × база, precision 5–40 %), `make_figure.py`.
- `evidence/remote/` — `predictions.json`, `LABELS_SEALED.json`, `JOINED.json`, `PREDICTION_LOCK.json`.
- `evidence/strong/` — `{{corpus}}_NLCE_{{baseline,minicheck,alignscore,factcg}}.json`.

Воспроизведение: `python3 analysis.py && python3 report.py` (numpy; seed 20261210, 1 000
бутстрепов, 500 перестановок). Полные таблицы 5/10/20/30/40 % — в CSV.
"""

(ROOT / "REPORT_RU.md").write_text(head)
print("wrote", ROOT / "REPORT_RU.md", len(head), "bytes")
