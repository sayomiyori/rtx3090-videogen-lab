<div align="center">

<img src="assets/hero-banner.svg" alt="rtx3090-videogen-lab — Замеры генерации видео и изображений на RTX 3090 sm_86" width="100%" />

<p>
  <a href="README.md">English</a> ·
  <strong>Русский</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="docs/borrow-matrix.md">Матрица заимствований</a> ·
  <a href="docs/stages.md">Лог 8 этапов</a> ·
  <a href="docs/engines.md">Движки</a> ·
  <a href="docs/setup.md">Запуск</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="llms.txt"><code>llms.txt</code></a> ·
  <a href="https://github.com/sayomiyori/qwen4-35b-a3b-lab">qwen4-35b-a3b-lab</a>
</p>

<p>
  <a href="assets/dashboard/badge-minimax-speedup.svg"><img src="assets/dashboard/badge-minimax-speedup.svg" alt="Ускорение 4.56x MiniMax-H3 на tela против ComfyUI (51.33 с vs 233.89 с)" width="32%" /></a>
  <a href="assets/dashboard/badge-vram-streaming.svg"><img src="assets/dashboard/badge-vram-streaming.svg" alt="Стриминг в 5.43 ГиБ VRAM на tela без потери скорости (51.24 с)" width="32%" /></a>
  <a href="assets/dashboard/badge-wan22-speed.svg"><img src="assets/dashboard/badge-wan22-speed.svg" alt="Ускорение 7.78x Wan 2.2 A14B с LightX2V 4-step LoRA (44.66 с vs 347.47 с)" width="32%" /></a>
</p>

<p>
  <a href="assets/dashboard/badge-imagegen-warm.svg"><img src="assets/dashboard/badge-imagegen-warm.svg" alt="2.51 с на прогретом сервере 1024x1024 FLUX.2-Klein-4B (ComfyUI+SageAttention)" width="32%" /></a>
  <a href="assets/dashboard/badge-warm-encode.svg"><img src="assets/dashboard/badge-warm-encode.svg" alt="0.62 с кодирование промпта 32B в tela serve (против 21.05 с холодной загрузки NVFP4)" width="32%" /></a>
  <a href="assets/dashboard/badge-engines-tested.svg"><img src="assets/dashboard/badge-engines-tested.svg" alt="35 замеренных прогонов на GPU 1 по 6 движкам и 10 изученным проектам" width="32%" /></a>
</p>

<p>
  <a href="#кратко">Кратко</a> ·
  <a href="#замеры">Замеры</a> ·
  <a href="#выбор-стека-под-3-ю-карту">Стек под 3-ю карту</a> ·
  <a href="#что-заимствуем">Что заимствуем</a> ·
  <a href="#топология-стенда">Стенд</a> ·
  <a href="#оговорки">Оговорки</a> ·
  <a href="#как-воспроизвести">Запуск</a> ·
  <a href="#документация">Документы</a>
</p>

</div>

---

Аппаратно верифицированный бенчмаркинг движков генерации видео и картинок на **NVIDIA RTX 3090 (24 ГиБ VRAM, `sm_86`)** с процессором **AMD EPYC 7543** и **503 ГиБ DDR4 ОЗУ** — для выбора оптимального продакшн-стека на третью видеокарту сервера [`qwen4-35b-a3b-lab`](https://github.com/sayomiyori/qwen4-35b-a3b-lab) (`GPU 0` и `GPU 2` не трогались, вся лаборатория работала строго в `CUDA_VISIBLE_DEVICES=1`).

Шесть движков реально измерены на GPU 1 (`tela`, `ComfyUI`, `edge-dit.cpp`, `stable-diffusion.cpp`, `cache-dit`, `mmgp`), ещё четыре проекта изучены на уровне исходников и совместимости колёс (`creatify-ai/native-video-inference`, `LightX2V`, `FastVideo`, `MagCache`, `nunchaku`). Все скрипты замеров ([`bench/measure.py`](bench/measure.py)), сырые логи и валидация контейнеров через PyAV/`ffprobe`/PNG-заголовки лежат в репозитории.

---

## Кратко

На одной **RTX 3090 (`sm_86`) + 503 ГиБ ОЗУ** единого движка-победителя для всех моделей нет — оптимальный стек разделяется по архитектуре весов:

- **MiniMax-H3 видео+аудио (`832×480`, 73 кадра + стерео, 25 шагов):** **`tela v0.5.18`** даёт **`51,33 с`** с `--spark on` + `--step-cache tea` (**ускорение 4,56×** против `233,89 с` в ComfyUI). С флагом `--vram-budget 6gb` движок стримит `40/50` блоков по PCIe с **нулевой просадкой скорости (`51,24 с`)** и пиком памяти всего **`5,43 ГиБ` VRAM** (вместо `23,22 ГиБ`). В режиме сервера `tela serve` кодировщик `Qwen3-VL 32B` закрепляется в ОЗУ, сжимая кодирование с `21,05 с` до **`0,62–0,68 с`** (`0,00 с` при попадании в кэш).
- **Wan 2.2 T2V A14B FP8 (28B MoE, `832×480`, 49 кадров):** дистиллированная 4-шаговая LoRA **LightX2V (rank64)** в `ComfyUI + SageAttention 1.0.6` (`2 High + 2 Low`, `cfg=1.0`) ускоряет 28B-модель с **`347,47 с`** (20 шагов) до **`44,66 с` на прогретом графе** (**7,78× быстрее**) и `49,18 с` на холодную (**7,06×**).
- **Картинки `1024×1024` (`FLUX.2-Klein-4B` / `Z-Image-Turbo`):** прогретый `ComfyUI + SageAttention 1.0.6` выдаёт PNG за **`2,51 с`** (`16,82 ГиБ`, **1,20×** быстрее базового SDPA `3,02 с`), а безпитоновый C++-сервер `edge-dit.cpp` (`ed-server` на cuDNN SDPA) считает кадр внутри за **`2,64 с`** (`1,78 с` сэмплинг; холодный `ed-cli` с предконвертированным `GGUF Q8_0` — `6,76 с` в `13,67 ГиБ`).

| Сценарий (`GPU 1 · RTX 3090 sm_86`) | База | Лучший замер | Эффект | Стек |
| :--- | ---: | ---: | ---: | :--- |
| **MiniMax-H3 FL2VA** (`832×480`, 73к + аудио, 25 шагов) | `233,89 с` | **`51,33 с`** · **`51,24 с`** (**`5,43 ГиБ`**) | **4,56×** · **−77% VRAM** | `tela v0.5.18` (`Spark + TeaCache`, `6gb`) |
| **Кодирование `Qwen3-VL 32B NVFP4`** | `21,05 с` | **`0,62 с`** (`0,00 с` кэш) | **34×** vs холодный fallback | `tela serve --spark on` (pinned RAM) |
| **Wan 2.2 T2V A14B FP8** (`832×480`, 49к, MoE) | `347,47 с` | **`44,66 с`** тёпл. (`49,18 с` хол.) | **7,78×** (**7,06×** хол.) | `ComfyUI + SageAttn + LightX2V 4-step` |
| **Wan 2.2 TI2V 5B** (`832×480`, 49к, 20 шагов) | `92,42 с` (`sd`) | **`33,33 с`** (Comfy) · **`60,37 с`** (`14,12 ГиБ`) | **1,53×** EasyCache (`sd`) | `ComfyUI SDPA` / `sd-cli EasyCache` |
| **FLUX.2-Klein-4B** (`1024×1024`, 4 шага, тёплый) | `3,02 с` | **`2,51 с`** (`2,64 с` ядро `ed-server`) | **1,20×** vs SDPA | `ComfyUI + SageAttn` / `edge-dit.cpp` |
| **Оффлоад/кэш DiT Wan 2.2 5B** (20 шагов, только DiT) | `12,53 с` | **`6,75 с`** (`DBCache`) · **`17,43 с`** (**`4,82 ГиБ`**) | **1,86×** · **1,28×** pinned vs pageable | `cache-dit 1.5.9` / `mmgp 3.8.2` |

---

## Замеры

### 1. MiniMax-H3 FL2VA (`832×480`, 73 кадра + стерео-аудио)

<p align="center">
  <a href="assets/dashboard/chart-minimax-h3.svg"><img src="assets/dashboard/chart-minimax-h3.svg" alt="График MiniMax-H3 на одной RTX 3090: tela 6 GiB 51.24 с, tela Spark+TeaCache 51.33 с, tela serve 63.50 с, tela Dense 73.43 с против ComfyUI 233.89 с" width="100%" /></a>
</p>

Полные цифры и поэтапные разложения (`enc / dit / vae`) собраны в [`benchmarks/results.json`](benchmarks/results.json) и [`docs/stages.md`](docs/stages.md). Ключевой факт: `tela --vram-budget 6gb` держит `10/50` блоков в VRAM и стримит `40/50` по PCIe за **`51,24 с` (`5,43 ГиБ`)** — идентично резидентным `51,33 с` (`22,59 ГиБ`) и **в 4,56× быстрее ComfyUI**.

### 2. Wan 2.2 (`TI2V 5B` и `T2V A14B FP8` MoE)

<p align="center">
  <a href="assets/dashboard/chart-wan22-acceleration.svg"><img src="assets/dashboard/chart-wan22-acceleration.svg" alt="Ускорение Wan 2.2 на RTX 3090: ComfyUI 5B 33.33 с, A14B + LightX2V 4-step 44.66 с против 347.47 с (7.78x), sd.cpp EasyCache 60.37 с на 14.12 ГиБ VRAM" width="100%" /></a>
</p>

- **LightX2V 4-step rank64 LoRA** радикально решает задачу тяжелой MoE-модели Wan 2.2 A14B (`347,47 с → 44,66 с`, **7,78×**).
- **`sd.cpp` + `--cache-mode easycache`** даёт **1,53×** (`92,42 с → 60,37 с`) при минимальном потреблении видеопамяти (**`14,12 ГиБ`** против `22,97 ГиБ` у ComfyUI).
- В микробенчмарке на реальных весах `wan2.2_ti2v_5B_fp16` (`9,31 ГиБ` BF16) **`cache-dit DBCache`** ускорил 20-шаговый цикл DiT в **1,86×** (`12,53 с → 6,75 с`), а **`mmgp` с `pinnedMemory=True`** уложил DiT в **`4,82 ГиБ` VRAM**, работая на **28% быстрее** обычного pageable-оффлоада (`17,43 с` против `22,30 с`).

### 3. Генерация изображений `1024×1024` и Парето VRAM ↔ скорость

<p align="center">
  <a href="assets/dashboard/chart-imagegen-3090.svg"><img src="assets/dashboard/chart-imagegen-3090.svg" alt="Сравнение движков на картинках 1024x1024: ComfyUI+SageAttention 2.51 с, ed-server compute 2.64 с, ComfyUI SDPA 3.02 с, ed-cli Q8_0 6.76 с, sd-cli FlashAttn 7.40 с" width="100%" /></a>
</p>

<p align="center">
  <a href="assets/dashboard/chart-vram-pareto.svg"><img src="assets/dashboard/chart-vram-pareto.svg" alt="Граница Парето VRAM vs Время на RTX 3090 24 ГиБ" width="100%" /></a>
</p>

---

## Выбор стека под 3-ю карту

1. **Для MiniMax-H3 видео+аудио:** **`sfumato-ai/tela` (`serve --spark on`)** — безоговорочный лидер (**3,19×–4,56×** vs ComfyUI, `0,62 с` pinned text encode, `5,43 ГиБ` режим стриминга без потери скорости).
2. **Для Wan 2.2 (5B &amp; A14B) и картинок:** **`ComfyUI` + `SageAttention` + `LightX2V` 4-step LoRA** (**`44,66 с`** для A14B, **`2,51 с`** для `FLUX.2-Klein-4B`, **`33,33–33,58 с`** для Wan 5B).
3. **Лёгкий C++-демон под картинки / минимум VRAM:** **`edge-dit.cpp`** (`ed-server` + `ed-convert Q8_0` → `2,64 с` вычисления, `13,67 ГиБ`) и **`stable-diffusion.cpp`** (`14,12 ГиБ` на Wan 2.2 5B с `EasyCache`).

---

## Что заимствуем

Подробный разбор по файлам и кернелам: [`docs/borrow-matrix.md`](docs/borrow-matrix.md).

- **`sfumato-ai/tela`:** асинхронное кольцо блоков (`native/src/plan/cache.cu`), Spark top-k с переиспользованием масок (`native/src/plan/spark.cpp`), закреплённый `Qwen3-VL` в RAM (`tela serve`), и CI-гейт против SASS-спиллов (`scripts/check_spills.py`, `scripts/perf_lint.py`).
- **`creatify-ai/native-video-inference`:** бюджетный пул pinned-памяти с уступкой фоновым I/O при появлении живого запроса (`core_infra/src/pinned_weights.rs`, `background_io.rs`) и SHA-256 кэш планов (`plan_cache.h`).
- **`THU-MIG/edge-dit.cpp`:** cuDNN SDPA + слияние Norm/RoPE/Modulation и офлайн-квантизация `ed-convert`.
- **`vipshop/cache-dit` / `ModelTC/LightX2V` / `mmgp`:** раздельные потоки H2D/D2H и `DBCache` (`cache_dit/offload/layerwise.py`), дистиллированные 4-step LoRA, `LightVAE`, и pinned-RAM swap в PyTorch (`mmgp.offload.all`).

---

## Оговорки

- **Ampere `sm_86` без нативных FP8/NVFP4 Tensor Cores:** `comfy_kitchen` на RTX 3090 честно пишет `Native ops: int8_tensorwise, convrot_w4a4` и `emulated ops: float8_e4m3fn, nvfp4`. Для Ampere предпочтительны **INT8 / Q8_0 / ConvRot / W4A4**.
- **`tela serve v0.5.18` + `--step-cache tea`:** падает с `Bus error` на старте демона (сам TeaCache работает идеально в `tela render` за `51,33 с`).
- **Формат весов `MiniMax-H3`:** `sd-cli` не поддерживает упакованный `NVFP4 AWQ` (`[1600, 5120, 1, 1]`), а `edge-dit.cpp` принимает BF16 или `GGUF Q4_K_M/Q8_0`.
- **Верификация медиа:** проверена целостность контейнеров/потоков и точное число кадров через `ffprobe`/PyAV/`PNG IHDR`; автоматические визуальные метрики VBench/FVD не запускались.

---

## Топология стенда

Полный снимок железа: [`logs/rig/rig-snapshot-2026-12-12.txt`](logs/rig/rig-snapshot-2026-12-12.txt). Лаборатория работала изолированно на **GPU 1 (`RTX 3090 24 GiB`, PCIe `00000000:82:00.0`)** с **AMD EPYC 7543** и **503 GiB ОЗУ**, не затрагивая рабочие `GPU 0` (`seppia`) и `GPU 2` (`Strata`).

---

## Как воспроизвести и документация

Инструкции сборки и точные команды: [`docs/setup.md`](docs/setup.md).

- [`docs/stages.md`](docs/stages.md) — хронология всех 8 этапов с ошибками и фиксами
- [`docs/engines.md`](docs/engines.md) — профили 6 протестированных движков и 4 изученных репо
- [`docs/borrow-matrix.md`](docs/borrow-matrix.md) — матрица инженерных заимствований
- [`docs/methodology.md`](docs/methodology.md) — стенд, изоляция GPU 1, промпт, телеметрия
- [`docs/faq.md`](docs/faq.md) — короткие практические ответы по RTX 3090 `sm_86`
- [`benchmarks/results.json`](benchmarks/results.json) &amp; [`benchmarks/raw/runs.csv`](benchmarks/raw/runs.csv) — сырые данные и отчёты

Лицензия репозитория: [MIT](LICENSE).
