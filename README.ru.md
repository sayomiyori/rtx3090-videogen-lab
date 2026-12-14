<div align="center">

<img src="assets/hero-banner.svg" alt="rtx3090-videogen-lab — Замеры генерации видео и изображений на RTX 3090 sm_86" width="100%" />

<p>
  <a href="README.md"><img src="assets/nav/lang-en-link.svg" height="22" alt="English" /></a>
  <img src="assets/nav/lang-ru-on.svg" height="22" alt="Язык: Русский" />
  <a href="docs/borrow-matrix.md"><img src="assets/nav/doc-matrix-ru.svg" height="22" alt="Матрица заимствований" /></a>
  <a href="docs/stages.md"><img src="assets/nav/doc-stages-ru.svg" height="22" alt="Лог 13 этапов" /></a>
  <a href="docs/engines.md"><img src="assets/nav/doc-engines-ru.svg" height="22" alt="Движки" /></a>
  <a href="docs/upscalers.md"><img src="assets/nav/doc-upscalers-ru.svg" height="22" alt="Апскейлеры" /></a>
  <a href="docs/setup.md"><img src="assets/nav/doc-setup-ru.svg" height="22" alt="Запуск" /></a>
  <a href="docs/faq.md"><img src="assets/nav/doc-faq-ru.svg" height="22" alt="FAQ" /></a>
  <a href="llms.txt"><img src="assets/nav/doc-llms.svg" height="22" alt="llms.txt" /></a>
  <a href="https://github.com/sayomiyori/qwen4-35b-a3b-lab"><img src="assets/nav/lab-qwen.svg" height="22" alt="qwen4-35b-a3b-lab" /></a>
</p>

<p>
  <a href="https://github.com/sayomiyori/rtx3090-videogen-lab/stargazers"><img src="https://img.shields.io/github/stars/sayomiyori/rtx3090-videogen-lab?style=flat-square&logo=github&color=C2410C&labelColor=0B0E16" alt="GitHub Stars" /></a>
  <a href="https://github.com/sayomiyori/rtx3090-videogen-lab/commits/main"><img src="https://img.shields.io/github/last-commit/sayomiyori/rtx3090-videogen-lab?style=flat-square&logo=git&color=0F766E&labelColor=0B0E16" alt="Last Commit" /></a>
  <img src="https://img.shields.io/badge/GPU%201-RTX%203090%2024%20GiB%20sm__86-C2410C?style=flat-square&logo=nvidia&logoColor=FB923C&labelColor=0B0E16" alt="GPU 1 RTX 3090 24 GiB sm_86" />
  <img src="https://img.shields.io/badge/tela-v0.5.20%205.83x-EA580C?style=flat-square&labelColor=0B0E16" alt="tela v0.5.20 5.83x" />
  <img src="https://img.shields.io/badge/PCIe%20Stream-5.43%20GiB%20(0%25%20loss)-0F766E?style=flat-square&labelColor=0B0E16" alt="PCIe Stream 5.43 GiB" />
</p>

<p>
  <a href="assets/dashboard/badge-minimax-speedup.svg"><img src="assets/dashboard/badge-minimax-speedup.svg" alt="Ускорение 5.83x MiniMax-H3 на tela v0.5.20 serve против ComfyUI (40.11 с vs 233.89 с)" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-vram-streaming.svg"><img src="assets/dashboard/badge-vram-streaming.svg" alt="Стриминг в 5.43 ГиБ VRAM на tela без потери скорости (51.24 с v0.5.18 / 52.21 с v0.5.20)" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-wan22-speed.svg"><img src="assets/dashboard/badge-wan22-speed.svg" alt="Ускорение 7.78x Wan 2.2 A14B с LightX2V 4-step LoRA (44.66 с vs 347.47 с)" width="32.5%" /></a>
</p>

<p>
  <a href="assets/dashboard/badge-imagegen-warm.svg"><img src="assets/dashboard/badge-imagegen-warm.svg" alt="2.51 с на прогретом сервере 1024x1024 FLUX.2-Klein-4B (ComfyUI+SageAttention)" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-warm-encode.svg"><img src="assets/dashboard/badge-warm-encode.svg" alt="0.00 с дисковый BlobStore промпта в tela v0.5.20 и 0.62 с pinned TE" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-engines-tested.svg"><img src="assets/dashboard/badge-engines-tested.svg" alt="72 замеренных прогона на GPU 1 по 7 движкам, 6 апскейлерам, модулям runtime/ и метрикам качества" width="32.5%" /></a>
</p>

<p>
  <a href="#кратко"><img src="assets/nav/sec-tldr-ru.svg" height="22" alt="Кратко" /></a>
  <a href="#замеры"><img src="assets/nav/sec-bench-ru.svg" height="22" alt="Замеры" /></a>
  <a href="#апскейлеры"><img src="assets/nav/sec-upscalers-ru.svg" height="22" alt="Апскейлеры" /></a>
  <a href="#выбор-стека-под-3-ю-карту"><img src="assets/nav/sec-stack-ru.svg" height="22" alt="Стек 3-й карты" /></a>
  <a href="#что-заимствуем-и-модули-runtime"><img src="assets/nav/sec-borrow-ru.svg" height="22" alt="Что заимствуем" /></a>
  <a href="#топология-стенда"><img src="assets/nav/sec-rig-ru.svg" height="22" alt="Стенд" /></a>
  <a href="#оговорки"><img src="assets/nav/sec-caveats-ru.svg" height="22" alt="Оговорки" /></a>
  <a href="#как-воспроизвести-и-документация"><img src="assets/nav/sec-repro-ru.svg" height="22" alt="Документы" /></a>
</p>

</div>

---

Аппаратно верифицированный бенчмаркинг движков генерации видео и картинок на **NVIDIA RTX 3090 (24 ГиБ VRAM, `sm_86`)** с процессором **AMD EPYC 7543** и **503 ГиБ DDR4 ОЗУ** — для выбора оптимального продакшн-стека на третью видеокарту сервера [`qwen4-35b-a3b-lab`](https://github.com/sayomiyori/qwen4-35b-a3b-lab) (`GPU 0` и `GPU 2` не трогались, вся лаборатория работала строго в `CUDA_VISIBLE_DEVICES=1`).

Семь движков реально измерены на GPU 1 (`tela v0.5.18` и `v0.5.20`, `ComfyUI`, `edge-dit.cpp`, `stable-diffusion.cpp`, `nunchaku` SVDQ-INT4, `cache-dit`, `mmgp`), четыре проекта изучены на уровне исходников (`creatify-ai/native-video-inference`, `LightX2V`, `FastVideo`, `MagCache`), а ключевые инженерные идеи **реализованы в [`runtime/`](runtime/__init__.py) и проверены на GPU 1 и локально (`13/13 OK`, 0 пропусков)**. Все скрипты замеров ([`bench/measure.py`](bench/measure.py)), аудит качества ([`bench/quality_eval.py`](bench/quality_eval.py)), сырые логи и валидация контейнеров через PyAV/`ffprobe`/PNG-заголовки лежат в репозитории.

---

## Кратко

На одной **RTX 3090 (`sm_86`) + 503 ГиБ ОЗУ** единого движка-победителя для всех моделей нет — оптимальный стек разделяется по архитектуре весов:

- **MiniMax-H3 видео+аудио (`832×480`, 73 кадра + стерео, 25 шагов):** обновление **`tela v0.5.18 → v0.5.20`** исправило `serve --step-cache tea` и дало **`40,11 с` по HTTP** (**ускорение 5,83×** против `233,89 с` в ComfyUI, ядро рендера **`39,22 с`**), а CLI `Spark+Tea` ускорился с `51,33 с` до **`47,13 с`** за счёт дискового `BlobStore` промптов (`0,00 с` encode вместо `4,16 с`). С `--vram-budget 6gb` движок стримит `40/50` блоков по PCIe в **`5,43 ГиБ` VRAM** (`51,24 с` в `v0.5.18`, `52,21 с` в `v0.5.20` при **−10,7 ГиБ ОЗУ**).
- **Wan 2.2 T2V A14B FP8 (28B MoE, `832×480`, 49 кадров):** дистиллированная 4-шаговая LoRA **LightX2V (rank64)** в `ComfyUI + SageAttention 1.0.6` (`2 High + 2 Low`, `cfg=1.0`) ускоряет 28B-модель с **`347,47 с`** (20 шагов) до **`44,66 с` на прогретом графе** (**7,78× быстрее**) и `49,18 с` на холодную (**7,06×**).
- **Картинки `1024×1024` (`FLUX.2-Klein-4B` / `Z-Image-Turbo`):** прогретый `ComfyUI + SageAttention 1.0.6` выдаёт `FLUX.2-Klein-4B` за **`2,51 с`** (`16,82 ГиБ`, **1,20×** к SDPA), `edge-dit.cpp` `ed-server` считает внутри за **`2,64 с`**, а **`nunchaku 1.2.1` SVDQuant INT4 (r32)** на `Z-Image-Turbo` ускоряет генерацию с `5,52 с` (`22,15 ГиБ` BF16 в ComfyUI) до **`3,29 с` на прогреве** (`3,59 с` холодный) при **`16,10 ГиБ` VRAM** (**1,68× быстрее** и **−6,05 ГиБ VRAM**).
- **Реализованный `runtime/` (`PinnedBlockRing` + `AdaptiveResidualCache`):** перенёс ключевые идеи `tela`, `cache-dit` и `mmgp` в наш модульный рантайм — на реальных весах `Wan 2.2 5B` 20-шаговый цикл DiT занял **`7,72 с`** (`386 мс/шаг`) при **`4,21 ГиБ` VRAM** (в **2,26× быстрее** `mmgp_pinned` `17,43 с` и на **60% меньше VRAM**, чем `cache-dit DBCache` `10,58 ГиБ`).

| Сценарий (`GPU 1 · RTX 3090 sm_86`) | База | Лучший замер | Эффект | Стек |
| :--- | ---: | ---: | ---: | :--- |
| **MiniMax-H3 FL2VA** (`832×480`, 73к + аудио, 25 шагов) | `233,89 с` | **`40,11 с`** (`serve`) · **`47,13 с`** (CLI) · **`51,24 с`** (**`5,43 ГиБ`**) | **5,83×** · **−77% VRAM** | `tela v0.5.20` (`serve + Spark + Tea`, `6gb`) |
| **Кодирование `Qwen3-VL 32B NVFP4`** | `21,05 с` | **`0,00 с`** (CLI BlobStore) · **`0,62 с`** (PIN) | Убирает рекодинг 32B | `tela v0.5.20` BlobStore / `serve` |
| **Wan 2.2 T2V A14B FP8** (`832×480`, 49к, MoE) | `347,47 с` | **`44,66 с`** тёпл. (`49,18 с` хол.) | **7,78×** (**7,06×** хол.) | `ComfyUI + SageAttn + LightX2V 4-step` |
| **Wan 2.2 TI2V 5B** (`832×480`, 49к, 20 шагов) | `92,42 с` (`sd`) | **`33,33 с`** (Comfy) · **`60,37 с`** (`14,12 ГиБ`) | **1,53×** EasyCache (`sd`) | `ComfyUI SDPA` / `sd-cli EasyCache` |
| **FLUX.2-Klein-4B** (`1024×1024`, 4 шага, тёплый) | `3,02 с` | **`2,51 с`** (`2,64 с` ядро `ed-server`) | **1,20×** vs SDPA | `ComfyUI + SageAttn` / `edge-dit.cpp` |
| **Оффлоад/кэш DiT Wan 2.2 5B** (20 шагов, только DiT) | `17,43 с` (`mmgp`) | **`6,75 с`** (`DBCache`) · **`7,72 с`** (**`4,21 ГиБ`**) | **2,26×** vs `mmgp` @ 4,2 ГиБ | `cache-dit` / [`runtime/`](runtime/__init__.py) |

---

## Замеры

### 1. MiniMax-H3 FL2VA (`832×480`, 73 кадра + стерео-аудио)

<p align="center">
  <a href="assets/dashboard/chart-minimax-h3.svg"><img src="assets/dashboard/chart-minimax-h3.svg" alt="График MiniMax-H3 на одной RTX 3090: tela v0.5.20 serve+Tea 40.11 с, tela v0.5.20 Spark+Tea CLI 47.13 с, tela 6 GiB streaming 51.24 с, tela v0.5.20 Dense 72.62 с против ComfyUI 233.89 с" width="100%" /></a>
</p>

Полные цифры и поэтапные разложения (`enc / dit / vae`) собраны в [`benchmarks/results.json`](benchmarks/results.json) и [`docs/stages.md`](docs/stages.md). Ключевой прорыв **`tela v0.5.20`**: `serve --spark on --step-cache tea` теперь работает стабильно и на повторном HTTP-запросе (`seed=43`, full cache hit) завершает 73 кадра + стерео-аудио за **`40,11 с` (`39,22 с` ядро)** — **5,83× быстрее ComfyUI**. В CLI дисковый `BlobStore` обнулил повторный encode промпта (`4,16 с → 0,00 с`, итог **`47,13 с`**), а режим `--vram-budget 6gb` снизил пик ОЗУ с `+31,66 ГиБ` до **`+20,91 ГиБ`** при сохранении **`5,43 ГиБ` VRAM** (`52,21 с`).

### 2. Wan 2.2 (`TI2V 5B` и `T2V A14B FP8` MoE)

<p align="center">
  <a href="assets/dashboard/chart-wan22-acceleration.svg"><img src="assets/dashboard/chart-wan22-acceleration.svg" alt="Ускорение Wan 2.2 на RTX 3090: ComfyUI 5B 33.33 с, A14B + LightX2V 4-step 44.66 с против 347.47 с (7.78x), sd.cpp EasyCache 60.37 с на 14.12 ГиБ VRAM" width="100%" /></a>
</p>

- **LightX2V 4-step rank64 LoRA** радикально решает задачу тяжелой MoE-модели Wan 2.2 A14B (`347,47 с → 44,66 с`, **7,78×**).
- **`sd.cpp` + `--cache-mode easycache`** даёт **1,53×** (`92,42 с → 60,37 с`) при минимальном потреблении видеопамяти (**`14,12 ГиБ`** против `22,97 ГиБ` у ComfyUI).
- В микробенчмарке на реальных весах `wan2.2_ti2v_5B_fp16` (`9,31 ГиБ` BF16) **`cache-dit DBCache`** ускорил 20-шаговый цикл DiT в **1,86×** (`12,53 с → 6,75 с`), **`mmgp` (`pinnedMemory=True`)** уложил DiT в **`4,82 ГиБ` VRAM** за `17,43 с`, а наш реализованный модуль [`runtime/`](runtime/__init__.py) (**`PinnedBlockRing` + `AdaptiveResidualCache`**) снизил время до **`7,72 с`** (`13,48 с` без кэша шагов) при **`4,21 ГиБ` VRAM** (**2,26× быстрее `mmgp_pinned`**).

### 3. Генерация изображений `1024×1024` и Парето VRAM ↔ скорость

<p align="center">
  <a href="assets/dashboard/chart-imagegen-3090.svg"><img src="assets/dashboard/chart-imagegen-3090.svg" alt="Сравнение движков на картинках 1024x1024: ComfyUI+SageAttention 2.51 с, ed-server compute 2.64 с, ComfyUI SDPA 3.02 с, ed-cli Q8_0 6.76 с, sd-cli FlashAttn 7.40 с" width="100%" /></a>
</p>

<p align="center">
  <a href="assets/dashboard/chart-vram-pareto.svg"><img src="assets/dashboard/chart-vram-pareto.svg" alt="Граница Парето VRAM vs Время на RTX 3090 24 ГиБ" width="100%" /></a>
</p>

Полный датасет: [`benchmarks/quality.json`](benchmarks/quality.json) (замеры на GPU 1: `ffmpeg` `libvmaf/ssim/psnr`, `LPIPS` AlexNet, `OpenCLIP ViT-B-32`, VBench-метрики консистентности и расстояние эмбеддингов видео `r3d_18`):

- **Детерминированность `tela v0.5.18 → v0.5.20` (Dense):** `SSIM = 1,0000`, `VMAF = 99,97`, `LPIPS = 0,0000`, `r3d18_cos_dist = 0,0000`.
- **`tela --vram-budget 6gb` против резидентного `Spark+Tea`:** побитово идентично (`SSIM = 1,000`, `LPIPS = 0,0000` относительно друг друга; против Dense: `SSIM = 0,9032`, `PSNR = 26,00 дБ`, `LPIPS = 0,1162`, `r3d18_cos_dist = 0,0137` при росте `CLIP Score 34,85 → 35,25` и `Subject Consistency 0,948 → 0,951`).
- **`edge-dit.cpp` `GGUF Q8_0` против `BF16` (`FLUX.2-Klein-4B`):** практически без потерь — **`SSIM = 0,9822`, `PSNR = 31,30 дБ`, `LPIPS = 0,0139`** (`CLIP 33,85`).
- **`sd.cpp EasyCache` (`Wan 2.2 5B`):** `SSIM = 0,8990`, `PSNR = 27,56 дБ`, `LPIPS = 0,1664`, `r3d18_cos_dist = 0,0607`, `CLIP 35,87` (выше базового `35,56`), при лёгком сглаживании резкости (`laplacian_var 43,1` vs `75,7`).
- **`LightX2V 4-step` (`Wan A14B`):** `cfg=1.0` дистиллированной LoRA даёт другую детерминированную траекторию (`SSIM = 0,5111`, `LPIPS = 0,6561`), но более высокую консистентность объекта (`0,912` vs `0,860`) и резкость (`207,7` vs `142,4`).
- **`nunchaku` SVDQuant INT4 (`Z-Image-Turbo`):** `CLIP 33,18` на прогреве (`30,76` на холоде), высокая резкость **`laplacian_var = 179,66`** (против `120,64` у BF16 в ComfyUI).
- **5-промптовый прогон качества ([`benchmarks/multiprompt_quality.json`](benchmarks/multiprompt_quality.json)):** по 5 разнотипным сценам (портрет, неоновая вывеска, архитектура, быстрое движение, предметка) `FLUX.2 Q8_0 vs BF16` даёт среднее **`SSIM 0,9743` / `PSNR 33,23 дБ` / `LPIPS 0,0161`**, а `MiniMax-H3 Spark+Tea vs Dense` (`39f`) — среднее **`SSIM 0,9509` / `PSNR 35,34 дБ` / `VMAF 63,35` / `LPIPS 0,0638` / `r3d_18 0,0091`** (`Subj 0,9719` vs `0,9705`).

---

## Апскейлеры

Полный разбор 13-го этапа, отчёт `/last30days`, аудит архитектуры **`STUDIO-ARTEGRA v6.0.0b1`** и все 30 замеров на GPU 1: [`docs/upscalers.md`](docs/upscalers.md).

<p align="center">
  <a href="assets/dashboard/chart-upscalers-3090.svg"><img src="assets/dashboard/chart-upscalers-3090.svg" alt="Бенчмарки видео- и 2D-апскейлеров на RTX 3090 GPU 1" width="100%" /></a>
</p>

- **Быстрый видео-апскейл `2×` (`832×480 → 1664×960`, 73к + звук):** **`tela v0.5.20 --upscaler relayvsr:x2 --vram-budget 3gb`** отрабатывает за **`4,38 с`** на **`2,20 ГиБ` VRAM** (`4,60 с` в `auto`), что в **5,9× быстрее холодного ComfyUI** (`25,77 с`, `7,58 ГиБ`), а в связке с генерацией MiniMax-H3 выдаёт `1664×960` за **`50,37 с`** (`+3,24 с` к базовой генерации).
- **Максимальная верность видео (VMAF / LPIPS):** **`PULSE 2x FP16`** (`7,10 с` всего / `2,61 с` GPU на `0,85 ГиБ`, **`LPIPS 0,1125 FR`, `VMAF 87,26`**) и **`4xNomosWebPhoto RealPLKSR`** (`22,89 с`, лучший **`VMAF 89,15 FR`, `SSIM 0,9434`**). Тяжёлый `SeedVR2 3B INT8` в `tela` быстрее ComfyUI в **2,76×** (`57,47 с` vs `158,57 с`).
- **2D-картинки `1024 → 2048 px`:** **`4xRealWebPhoto_v4_dat2`** в `FP16` на Ampere тихо переполняется в чёрный PNG (`12 КБ`), а в **`BF16`** становится лидером точности (**`LPIPS 0,0923 FR`**, минимум ореолов **`halo_p99 18,67`**, `16,64 с` warm). Среди диффузионных 2D-апскейлеров лидирует **`Kandinsky ImageSR 2.0 W4A8-ConvRot`** (**`9,10 с` warm** при `7,43 ГиБ`, `LPIPS 0,1812 FR`), а **`PULSE 2x`** работает за **`0,10 с` warm** (`0,56 ГиБ`, `PSNR 33,10 дБ`).
- **Artegra Enhancer v6 (`STUDIO-ARTEGRA`) и `edge3f` Halo Reduction:** аудит кода показал, что это многопроходный креативный ArchViz-рестайлер картинок (`DAT-2` → `Juggernaut XL` + `TTPlanet Tile` + `MistoLine` + `SAM 3.1` + `Hyper-SDXL` + `v4_finish_halo`), а не видео-апскейлер. Его пост-фильтр **`v4_finish_halo` (`edge3f`)** сохраняет структуру (`PSNR 31,25 дБ`, `SSIM 0,9006`) и поднимает микроконтраст (`Laplacian 287 → 441`), но из-за CPU SciPy добавляет **`+35,86 с`** на кадр `2048px` (`52,50 с` с `DAT-2`).

---

## Выбор стека под 3-ю карту

1. **Для MiniMax-H3 видео+аудио:** **`sfumato-ai/tela` (`v0.5.20 serve --spark on --step-cache tea`)** — безоговорочный лидер (**5,83×** vs ComfyUI на прогретом демоне `40,11 с`, `0,00 с` disk BlobStore / `0,62 с` pinned encode, `5,43 ГиБ` стриминг без потери скорости) + `--upscaler relayvsr:x2` для быстрого `1664×960` за `+3,2 с`.
2. **Для Wan 2.2 (5B &amp; A14B) и картинок:** **`ComfyUI` + `SageAttention` + `LightX2V` 4-step LoRA** (**`44,66 с`** для A14B, **`2,51 с`** для `FLUX.2-Klein-4B`, **`33,33–33,58 с`** для Wan 5B).
3. **Для 2D-апскейла картинок (`1024 → 2048`):** **`PULSE 2x FP16`** (`0,10 с` warm), **`4xRealWebPhoto DAT-2 BF16`** (эталон без ореолов, `LPIPS 0,092`), **`Kandinsky ImageSR 2.0 W4A8`** (`9,10 с` диффузионное восстановление деталей).
4. **Лёгкий C++-демон и свой рантайм [`runtime/`](runtime/__init__.py):** **`edge-dit.cpp`** (`ed-server` + `ed-convert Q8_0` → `2,64 с`, `13,67 ГиБ`), **`stable-diffusion.cpp`** (`14,12 ГиБ` на Wan 2.2 5B с `EasyCache`), и модули [`runtime/`](runtime/__init__.py) для PyTorch DiT (**`7,72 с` @ `4,21 ГиБ`**, fail-closed SASS/perf-lint гейт).

> **Базовый профиль `daily` + быстрые профили «в лоб» (`tela-full` / `comfy`) на GPU 1:** По умолчанию (`hardpro-media-stack.target`) поднят **`daily`** Always-On контур в **`17 014 МиБ` (`16,62 ГиБ`)** (`ed-server` `12 748 МиБ` + `tela serve --vram-budget 6gb` `3 960 МиБ` + [`runtime/upscaler_server.py`](runtime/upscaler_server.py) `--resident pulse2x` `258 МиБ`, [`coresidency_gpu1_verify.log`](benchmarks/raw/logs/coresidency_gpu1_verify.log)). Под тяжёлые задачи [`runtime/media_router.py`](runtime/media_router.py) (`:8180`) автоматически по модели (`minimax-h3-fast`/`seedvr2` → **`tela-full`**, `wan2.2-a14b`/`z-image-turbo` → **`comfy`**) или явно через `POST /v1/profile` и [`deploy/switch_profile.sh`](deploy/switch_profile.sh) переключает карту в режим «в лоб» и возвращает обратно: `daily` → `comfy` (`Wan 2.2 A14B`, `57,39 с`, `22 297 МиБ`) → `daily` (`15,44 с`) → `FLUX.2 → H3 I2V + RelayVSR x2` (`31,58 с`, `1664×960`, [`systemd_handover_i2v_gpu1.log`](benchmarks/raw/logs/systemd_handover_i2v_gpu1.log)); и `daily` → `tela-full` (`minimax-h3-fast` `39f`, `20,74 с` ядро / `30,78 с` с переключением, `23 161 МиБ`) → `daily` (`11,17 с`, [`profile_switch_tela_full_gpu1.log`](benchmarks/raw/logs/profile_switch_tela_full_gpu1.log)). Прод-юниты [`deploy/systemd/`](deploy/systemd/hardpro-media-stack.target) нацелены на **GPU 2** с защитой `check_gpu_guard.py`.

---

## Что заимствуем и модули `runtime/`

Подробный разбор по файлам и кернелам: [`docs/borrow-matrix.md`](docs/borrow-matrix.md). Ключевые идеи уже реализованы в [`runtime/`](runtime/__init__.py):

- **[`runtime/pinned_ring.py`](runtime/pinned_ring.py)** (`tela` + `mmgp` + `cache-dit`): `HostBudget` (проверка `/proc/meminfo` `MemAvailable`) + `PinnedBlockRing` с перекрытием H2D-переноса блоков на отдельном CUDA stream (`13,48 с` на GPU 1 в `4,21 ГиБ` VRAM — **1,29×** быстрее `mmgp_pinned`).
- **[`runtime/residual_cache.py`](runtime/residual_cache.py)** (`tela` `step_cache` + `DBCache` + `MagCache`): `AdaptiveResidualCache` L1 residual-кэш шагов диффузии с fallback-защитой (`7,72 с` в паре с `PinnedBlockRing` при `10/20` пропущенных шагах).
- **[`runtime/upscaler_server.py`](runtime/upscaler_server.py)** (`spandrel` + `PULSE` + `Kandinsky` + `Artegra`): единый HTTP-сервер 2D-апскейлеров в одном CUDA-контексте (`258 МиБ` с резидентным `pulse2x`, строгий `bfloat16` для `dat2-bf16` и `artegra-dehalo`, `/unload`).
- **[`runtime/media_router.py`](runtime/media_router.py)** (`native-video-inference` + `LightX2V`): `IdlePrewarmGate` + `GpuLeaseManager` + `VramLifecycleController` (3 профиля `daily` / `tela-full` / `comfy`) + `POST /v1/profile` и 14 маршрутов на `:8180`.
- **[`runtime/perf_gate.py`](runtime/perf_gate.py)** (`tela` Law 4 / `perf_lint.py`): статический линт (`violations=0` на `runtime/`) + fail-closed `cuobjdump` проверщик регистровых спиллов (`[perf_gate:sass] checked=3 findings=0`).
- **[`deploy/systemd/`](deploy/systemd/hardpro-media-stack.target)** + [`deploy/install_systemd.sh`](deploy/install_systemd.sh) + [`deploy/switch_profile.sh`](deploy/switch_profile.sh): user-юниты под **GPU 2** (`daily` в автозапуске через `--enable`, тяжёлые `tela-full`/`comfyui` с `Conflicts=` по запросу) и `check_gpu_guard.py`.

---

## Оговорки

- **Ampere `sm_86` без нативных FP8/NVFP4 Tensor Cores:** `comfy_kitchen` на RTX 3090 честно пишет `Native ops: int8_tensorwise, convrot_w4a4` и `emulated ops: float8_e4m3fn, nvfp4`. Для Ampere предпочтительны **INT8 / Q8_0 / ConvRot / W4A4**.
- **`tela serve` TeaCache (`v0.5.18` → `v0.5.20`) и ишью `ffmpeg`:** в `v0.5.18` флаг `--step-cache tea` на `serve` вызывал `Bus error`; в **`v0.5.20`** он полностью исправлен (**`45,13 с` → `40,11 с` HTTP**). В окружениях без `~/.local/bin` в `PATH` бинарь падал на `progress=99` (`ffmpeg: posix_spawnp failed`) — завели ишью [`sfumato-ai/tela#309`](https://github.com/sfumato-ai/tela/issues/309), которое апстрим уже закрыл (`2026-12-12`).
- **Формат весов `MiniMax-H3`:** `sd-cli` не поддерживает упакованный `NVFP4 AWQ` (`[1600, 5120, 1, 1]`), а `edge-dit.cpp` принимает BF16 или `GGUF Q4_K_M/Q8_0`.
- **Границы перцептивных метрик:** в [`benchmarks/quality.json`](benchmarks/quality.json) измерены `VMAF`, `SSIM`, `PSNR`, `LPIPS`, `OpenCLIP`, VBench-метрики и однопромптовая дистанция `r3d_18`; полноценный FVD требует выборки из `2048+` промптов.

---

## Топология стенда

Полный снимок железа: [`logs/rig/rig-snapshot-2026-12-12.txt`](logs/rig/rig-snapshot-2026-12-12.txt). Лаборатория работала изолированно на **GPU 1 (`RTX 3090 24 GiB`, PCIe `00000000:82:00.0`)** с **AMD EPYC 7543** и **503 GiB ОЗУ**, не затрагивая рабочие `GPU 0` (`seppia`) и `GPU 2` (`Strata`).

---

## Как воспроизвести и документация

Инструкции сборки и точные команды: [`docs/setup.md`](docs/setup.md).

- [`docs/stages.md`](docs/stages.md) — хронология всех 13 этапов (`v0.5.20`, `runtime/`, `nunchaku`, апскейлеры, аудит качества)
- [`docs/upscalers.md`](docs/upscalers.md) — исследование `/last30days`, разбор `STUDIO-ARTEGRA v6` (`edge3f`) и 30 замеров апскейлеров
- [`docs/engines.md`](docs/engines.md) — профили 7 протестированных движков и 4 изученных репо
- [`docs/borrow-matrix.md`](docs/borrow-matrix.md) — матрица инженерных заимствований и модули `runtime/` (`13/13` тестов локально и на GPU)
- [`docs/methodology.md`](docs/methodology.md) — стенд, изоляция GPU 1, промпт, телеметрия
- [`docs/faq.md`](docs/faq.md) — короткие практические ответы по RTX 3090 `sm_86`
- [`benchmarks/results.json`](benchmarks/results.json) &amp; [`benchmarks/quality.json`](benchmarks/quality.json) &amp; [`benchmarks/multiprompt_quality.json`](benchmarks/multiprompt_quality.json) &amp; [`benchmarks/raw/runs.csv`](benchmarks/raw/runs.csv) — сырые данные и аудит качества

Лицензия репозитория: [MIT](LICENSE).
