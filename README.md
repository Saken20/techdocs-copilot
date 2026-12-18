# TechDocs Copilot

> **English summary.** Multimodal RAG copilot for field service engineers. It ingests PDF
> manuals, scans, tables and schematics (PyMuPDF blocks with bbox, `find_tables`, RapidOCR +
> VLM for scans, `qwen3-vl:2b` descriptions of diagrams), indexes them with BM25 + bge-m3 in
> Qdrant + RRF + a bge-reranker cross-encoder, and keeps an equipment graph
> (model -> assembly -> part -> error code -> procedure) in SQL tables. Five retrieval
> pipelines can be switched for ablation, including an agentic one that picks
> text/table/diagram/graph tools and reformulates weak queries. Answers cite document, page
> and bbox (highlighted in a PDF.js viewer), procedures come back as a JSON-schema checklist,
> and missing answers are reported honestly in Kazakh, Russian or English. Voice mode:
> faster-whisper -> RAG -> Piper. Everything runs on a 4 GB laptop GPU with `qwen3:1.7b`, and
> every model sits behind a Protocol with an offline fake, so tests and CI need no models.
> Headline (test split, live models): hit@5 0.92, faithfulness 0.91 (LLM judge),
> citation page accuracy 0.94, «not found» precision 1.00.

Мультимодальный RAG-копилот для сервисных инженеров: PDF-руководства, сканы, таблицы и
схемы, граф «модель → узел → деталь → код ошибки → процедура», агентный retrieval, цитаты с
подсветкой области на странице PDF, пошаговые чек-листы и голосовой режим. Казахский,
русский и английский. Self-hosted модели через OpenAI-совместимый API (Ollama / vLLM).

Демо-сценарий и вывод живого прогона: раздел «Демо» ниже (GIF/видео ещё не
записано). Все метрики: [evals/results.md](evals/results.md).

## Проблема

Сервисный инженер стоит у лифта или компрессора, руки заняты. Нужно быстро понять, что
значит код E-32, какая деталь виновата, где она на схеме и как её проверить. Документация —
это десятки PDF: сканы бюллетеней без текстового слоя, таблицы кодов ошибок, электрические
схемы, где смысл несут обозначения (B1, KM1, X2:3), и руководства на разных языках. Обычный
текстовый RAG теряет таблицы и схемы, не умеет вопросы «какие ошибки связаны с узлом X»
и не показывает, где именно на странице написан ответ.

## Решение

| Задача | Как сделано |
|---|---|
| Структура PDF | PyMuPDF: блоки с bbox, заголовки по размеру шрифта, `find_tables()` — каждая строка таблицы отдельный чанк с заголовком таблицы и bbox строки |
| Сканы | страница без текстового слоя → RapidOCR находит строки → `qwen3-vl:2b` читает кириллицу по кропам (у встроенного распознавателя RapidOCR нет кириллицы) |
| Схемы | векторные рисунки и картинки вырезаются в PNG, VLM описывает их, описание индексируется вместе со ссылкой на кроп; кеш по sha256(кроп + модель + промпт) |
| Инкрементальная переиндексация | sha256 файла в манифесте → неизменённые PDF пропускаются; у изменённых сравниваются `content_hash` чанков, переэмбеддятся только новые |
| Поиск | BM25 (токенизатор держит `E-32`, `LF-1000`, `P-LF-02` целиком) + bge-m3 в Qdrant → RRF → bge-reranker-v2-m3; фильтр по модели оборудования из вопроса |
| Граф | SQL-таблицы `entities`/`relations` с provenance (chunk_id), правила по таблицам + LLM-извлечение из текста с валидацией по известным сущностям |
| Агентный retrieval | LLM выбирает инструменты (text / table / diagram / graph) и пишет запрос; если реранкер оценил результат слабо — до 2 переформулировок |
| Ответ | цитаты doc + page + bbox (сужается до строк, совпавших с ответом), чек-лист процедуры по JSON schema, «не найдено» на языке вопроса |
| Голос | faster-whisper (small) → короткий ответ RAG → Piper (kk_KZ-issai-high, ru_RU-irina-medium) |
| UI | FastAPI + Jinja + HTMX, PDF.js (вендорен) справа, клик по цитате подсвечивает bbox |

## Архитектура

```mermaid
flowchart LR
  subgraph Ingest["ingest worker"]
    PDF[PDF / scans] --> PM[PyMuPDF: blocks, headings, find_tables, figure crops]
    PM -->|scanned page| OCR[RapidOCR detect + VLM read]
    PM -->|diagram crop| VLM[qwen3-vl:2b description, hash cache]
    PM --> CH[chunks + content_hash + bbox]
    OCR --> CH
    VLM --> CH
    CH --> GX[graph extraction: table rules + LLM]
  end
  CH --> BM[(BM25 in-memory)]
  CH --> QD[(Qdrant: bge-m3 vectors)]
  CH --> SQL[(SQLite / Postgres: chunks, entities, relations)]
  GX --> SQL
  subgraph API["FastAPI"]
    Q[question / voice] --> R{pipeline}
    R --> BM & QD --> RRF[RRF fusion]
    R --> G[graph walk 1-2 hops] --> RRF
    RRF --> RR[bge-reranker-v2-m3]
    RR --> ANS[answer: citations / checklist / not found]
    ANS --> LLM[qwen3:1.7b via OpenAI-compatible API]
  end
  SQL --> G
  ANS --> UI[HTMX chat + PDF.js bbox highlight]
  ASR[faster-whisper] --> Q
  ANS --> TTS[Piper TTS]
```

Агентный режим:

```mermaid
sequenceDiagram
  participant U as Engineer
  participant A as AnswerService
  participant P as Agentic retriever
  participant L as LLM (qwen3:1.7b)
  participant T as Tools (text / table / diagram / graph)
  participant X as Reranker
  U->>A: "Какие ошибки связаны с приводом дверей LF-1000?"
  A->>A: unknown model/code in question? -> "не найдено"
  A->>P: retrieve(question)
  P->>L: ToolPlan (JSON schema): tools + search query
  L-->>P: {tools: [graph, table], query: "..."}
  loop up to 1 + 2 reformulations
    P->>T: run selected tools (graph walk, filtered hybrid search)
    T-->>P: candidates (RRF)
    P->>X: rerank against the original question
    X-->>P: scores
    alt best score >= 2 x not_found_threshold
      P-->>A: top-5 + graph summary
    else weak result
      P->>L: Reformulation (JSON schema)
      L-->>P: new query
    end
  end
  A->>L: answer from numbered context (or checklist schema)
  L-->>A: text with [n] / checklist
  A-->>U: answer + citations (doc, page, bbox) -> PDF.js highlight
```

Модули (`src/techdocs`): `ingest/` (PDF, OCR, инкрементальный ингест), `index/` (BM25,
Qdrant, RRF, реранкер), `graph/` (извлечение и обход), `retrieval/` (5 пайплайнов),
`answer/` (цитаты, чек-листы, «не найдено»), `voice/`, `api/` (FastAPI + HTMX + PDF.js),
`llm/` (OpenAI-совместимый клиент с вырезанием `<think>`, фейки), `core/` (настройки,
Protocol-интерфейсы моделей, JSON-логи, OpenTelemetry).

## Как запустить

### Офлайн (без моделей и Docker)

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
make test            # pytest: фейковые LLM/VLM/эмбеддинги/реранкер/ASR/TTS
make demo-offline    # DoD-сценарии на фейках и временном индексе
make eval-fake       # прогон eval-харнесса на фейках (проверка обвязки, не метрики)
```

### С локальными моделями (Ollama на хосте)

```bash
ollama pull qwen3:1.7b && ollama pull qwen3-vl:2b && ollama pull bge-m3
pip install -e ".[dev,gen,ocr,rerank,voice,load]"
cp .env.example .env
make ingest          # 42 PDF -> var/ (Qdrant local mode + SQLite), ~19 мин с VLM
make serve           # UI и API: http://localhost:8000
make demo            # сценарии DoD на живых моделях
```

Локальные модели в `models/` (gitignored): `BAAI/bge-reranker-v2-m3`,
`Systran/faster-whisper-small`, Piper `kk_KZ-issai-high` и `ru_RU-irina-medium`
(`huggingface-cli download <repo> --local-dir models/<name>`, голоса Piper — из
`rhasspy/piper-voices`). Без них реранкер/голос недоступны, остальное работает.

### Полный стек (Docker)

```bash
make up              # qdrant, postgres, jaeger, ingest-worker, api; LLM = Ollama на хосте
make up-vllm         # + vLLM (profile vllm)
make up-ollama       # + Ollama в контейнере (profile ollama)
```

`docker compose up` поднимает ingest worker, API с UI, Qdrant (сервер), Postgres (граф и
чанки) и Jaeger (трейсы OpenTelemetry). Внешний OpenAI-совместимый API включается через
`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` в `.env`.

### Evals

```bash
make eval            # test split, пайплайн по умолчанию -> evals/results.md
make eval-ablation   # все 5 пайплайнов на test (часы на 4 ГБ GPU)
make eval-voice      # голосовой round-trip, ru/kk
make serve & make load API_URL=http://127.0.0.1:8000   # Locust 1/10/50 пользователей
```

## Метрики

Корпус синтетический (CC0, [data/SOURCES.md](data/SOURCES.md)): 4 модели оборудования,
42 PDF (6 сканов, 12 схем), 281 вопрос с разметкой doc + page + bbox. Вопросы разбиты на
dev/test **по шаблонам формулировок**: настройка только на dev (101), цифры ниже — test (180,
из них 24 без ответа в документах). Модели: `qwen3:1.7b` (ответы и LLM-судья),
`bge-m3`, `bge-reranker-v2-m3` на CPU; ноутбук с RTX 3050 4 ГБ и ~6 ГБ RAM.

**Итог на test, пайплайн по умолчанию `hybrid_rerank_graph`:**

| Метрика | Значение | Цель ТЗ |
|---|---|---|
| Retrieval hit@5 / MRR@5 (156 вопросов с ответом) | **0.92** / 0.81 | ≥ 0.85 |
| Correctness, LLM-судья | 0.90 | ≥ 0.8 |
| Correctness, строгий fact match (обязательные факты в ответе) | **0.77** | — |
| Faithfulness, LLM-судья / идентификаторы из контекста | 0.91 / 1.00 | ≥ 0.9 |
| Citation page accuracy / средний IoU bbox | **0.94** / 0.66 | ≥ 0.9 |
| «Не найдено»: precision / recall (24 вопроса без ответа) | **1.00** / 0.83 | ≥ 0.85 |
| Латентность ответа p50 / p95 (реранкер на CPU) | 15.3 / 20.7 с | — |

**Ablation (test, 180 вопросов):**

| Пайплайн | hit@5 | Fact match | Судья | Faithful | Cite page | NF prec. | p50 |
|---|---|---|---|---|---|---|---|
| `bm25` | 0.74 | 0.57 | 0.71 | 0.77 | 0.85 | 0.57 | 0.5 с |
| `hybrid` (+ bge-m3, RRF) | 0.85 | 0.69 | 0.79 | 0.82 | 0.87 | 0.76 | 0.6 с |
| `hybrid_rerank` (+ cross-encoder) | **0.94** | **0.79** | 0.89 | 0.89 | **0.98** | 1.00 | 14.5 с |
| `hybrid_rerank_graph` (+ граф) | 0.92 | 0.77 | **0.90** | **0.91** | 0.94 | 1.00 | 15.3 с |
| `agentic` (планировщик qwen3:1.7b) | 0.81 | 0.61 | 0.74 | 0.84 | 0.87 | 0.53 | 15.7 с |

Каждая ступень до реранкера даёт измеримый прирост. Граф улучшает только «связочные»
вопросы (fact match в категории `graph` 0.90 → 0.96), но мешает вопросам по сборочным
схемам и процедурам, поэтому в сумме он на уровне `hybrid_rerank`. Агентный режим с
планировщиком 1.7B хуже статического пайплайна: модель часто выбирает не тот инструмент.

**Срезы (test, по умолчанию):** таблицы — fact match 0.80 / hit@5 0.96 (n=51); схемы — 0.61 /
0.79 (n=28); граф — 0.96 / 1.00 (n=28); процедуры — 0.77 / 1.00 (n=23); сканы — 0.50 / 0.69
(n=16). По языкам fact match: en 0.88, ru 0.73, kk 0.53.

**Голос (вопросы синтезированы Piper, 6 на язык):** ru — WER 0.67 (коды произносятся
словами), правильный ответ в 4 из 6, круг p50 21.7 с; kk — WER 0.98, 0 из 6 (не работает).

**Нагрузка (Locust, одна RTX 3050 4 ГБ, реранкер на CPU):** 1 пользователь — p50 17 с,
0 ошибок; 10 — p50 96 с, 6 из 22 запросов > 180 с; 50 — почти всё > 180 с. Потолок
~4 ответа/мин, упирается в CPU-реранкер, а не в GPU: интерактивно эта машина держит 1-2
инженеров.

Подробности, срезы по категориям и языкам, ограничения метрик:
[evals/results.md](evals/results.md). 30 ответов вынесены на ручную проверку в
[evals/manual_review.md](evals/manual_review.md) (колонка вердикта пока пустая).

## Почему такие решения

**PyMuPDF, а не Docling.** Docling даёт хорошую разметку (layout-модель, TableFormer), но
тянет torch-модели layout/таблиц и несколько гигабайт RAM; на машине с 6 ГБ RAM, где уже
живут Ollama, реранкер и Whisper, это не помещается одновременно. PyMuPDF работает
без моделей, за миллисекунды на страницу, и сразу отдаёт то, что нужно для цитат: bbox
каждого блока, строки и ячейки в координатах PDF (те же, что у PDF.js). `find_tables()`
достаточно для «цифровых» таблиц из генератора/САПР. Цена: сложные таблицы со
слитыми ячейками и многоколоночная вёрстка распознаются хуже, чем у Docling, а сканы
идут отдельным путём (OCR + VLM). Интерфейс парсера узкий (`PdfParser.parse → chunks`),
так что Docling можно подключить вторым парсером для «трудных» документов.

**Граф в SQL-таблицах, а не Neo4j.** Нужны обходы на 1-2 шага («узел → его детали →
их коды ошибок → процедура»), а не произвольные графовые алгоритмы. Две таблицы
(`entities`, `relations` с `chunk_id` и `method`) в SQLite/Postgres делают это обычными
индексированными запросами, и каждое ребро ссылается на чанк-источник — граф сразу даёт
цитату. Neo4j — это JVM с heap от ~1 ГБ: в 6 ГБ RAM рядом с моделями ему нет места, плюс
лишний сервис в compose и в тестах. Postgres всё равно нужен для чанков, в тестах тот же код
работает на SQLite в памяти. Если понадобятся длинные пути или графовая аналитика, схема
переносится в Neo4j/Apache AGE без изменения интерфейса `GraphRetriever`.

**Строка таблицы = чанк.** Вопросы по кодам ошибок и каталогу — это вопросы про одну строку.
Чанк-строка с заголовками колонок и названием документа даёт точный bbox для подсветки и
точный якорь для графа, а BM25 с токенизатором, который не режет `E-32`, находит её даже
там, где dense-эмбеддинг путает соседние коды.

**Реранкер + RRF, а не веса.** BM25 и косинус в разных шкалах; RRF объединяет по рангам
без подбора весов. Cross-encoder затем ранжирует 20 кандидатов относительно исходного
вопроса и даёт откалиброванный скор, по которому работает порог «не найдено» и решение
агента о переформулировке.

**Граф как доказательство, а не как ответ.** Обход графа добавляет кандидатов в RRF и
сводку связей первым фрагментом контекста; строки-источники получают небольшую надбавку к
скору реранкера. Имя-подобные якоря (по эмбеддингу названий узлов/деталей) включаются
только для «связочных» вопросов (коды, детали, процедуры, узлы): на dev без этого граф
перехватывал вопросы про параметры и ронял hit@5 (0.75 → 0.97 на dev после исправлений) (см. «Настройка на dev» в results.md).

**Честное «не найдено» в три слоя.** (1) Идентификаторы из вопроса (модель, код, деталь,
процедура), которых нет ни в одном документе → сразу «не найдено». (2) Скор реранкера ниже
порога → «не найдено». (3) LLM просят вернуть `NOT_FOUND`; маленькая модель часто
перефразирует отказ, поэтому перефразировки тоже распознаются.

**Каждая модель за Protocol.** `LLM`, `VLM`, `Embedder`, `Reranker`, `OCREngine`, `ASR`,
`TTS` — протоколы в `core/protocols.py`; фейки детерминированы, поэтому все тесты и CI
идут без моделей и Docker, а живые модели подключаются конфигом.

## Ограничения и что дальше

- **Маленькая модель.** Всё измерено на `qwen3:1.7b` (её вмещает 4 ГБ GPU), а не на 7-14B из
  ТЗ. Основные ошибки ответа — её: в чек-листах она добавляет инструменты и предупреждения,
  которых нет в контексте; на казахские вопросы часто отвечает русской строкой из таблицы;
  казахский отказ («... бар емес») иногда не распознаётся как «не найдено».
- **Судья слишком мягкий.** LLM-судья — та же 1.7B-модель; он засчитывает ответы без
  ключевого факта (совпадение с детерминированным fact match ~0.76). Поэтому в таблицах
  рядом стоит строгий fact match, а 30 ответов вынесены на ручную проверку.
- **Сканы.** У RapidOCR нет кириллического распознавателя, строки читает VLM по кропам; часть
  строк теряется или искажается (пример: «биолпетень» вместо «бюллетень», пропавшие поля
  акта). Это самый слабый срез по retrieval.
- **Голос на казахском не работает end-to-end.** Голос Piper kk не произносит латинские коды
  (`LF-1000`, `E-32`), поэтому Whisper-small слышит мусор. Тестовые вопросы для голоса
  синтезированы TTS, живых записей нет. Whisper и реранкер работают на CPU (нет CUDA-сборки
  torch / cuBLAS), отсюда 20-55 с на голосовой круг.
- **Нагрузка.** Одна GPU 4 ГБ, Ollama и CPU-реранкер: система держит одного-двух инженеров
  в интерактивном режиме, дальше очередь (см. таблицу нагрузки). vLLM в compose есть, но на
  этой машине не измерялся.
- **Корпус синтетический** (42 PDF, 4 модели). На реальных руководствах таблицы и схемы
  сложнее; PyMuPDF `find_tables` там может потребовать Docling как второй парсер.

Что дальше: модель 7B+ на vLLM и замер нагрузки на нормальной GPU; CUDA-сборка torch для
реранкера и Whisper; стриминг ответа и TTS (сейчас голос отдаётся целиком); распознаватель
кириллицы для RapidOCR вместо VLM; транслитерация кодов для kk TTS; ручная разметка 30
ответов и калибровка судьи по ней; живые голосовые записи инженеров.

## Структура

```
02-techdocs-copilot/
├── src/techdocs/        # код (см. «Модули» выше)
├── data/                # генератор корпуса, 42 PDF, docs_v2, questions.jsonl, SOURCES.md
├── evals/               # run.py, metrics.py, judge.py, voice.py, load.py, locustfile.py,
│                        # runs/ (сырые результаты), results.md, manual_review.md
├── tests/               # pytest на фейках (unit + integration)
├── docker-compose.yml, Dockerfile, Makefile, .env.example
└── models/, var/        # локальные модели и индекс (gitignored)
```

## Демо

The scenarios match the Definition of Done. A recorded GIF/video is not committed yet; this
page is the recording script plus what a live run on the dev machine (RTX 3050 4 GB, Ollama
`qwen3:1.7b`, CPU reranker and Whisper) actually printed.

### 0. Prepare (once)

```bash
make install-all          # package + ocr, rerank, voice, load extras
make ingest               # 42 PDFs -> var/ (about 19 min with VLM diagram/OCR reading)
make serve                # UI + API on http://localhost:8000
```

Ollama must have `qwen3:1.7b`, `qwen3-vl:2b` and `bge-m3`. The reranker, Whisper and Piper
voices are read from `models/` (see the README). With Docker: `make up`.

### 1. Error code -> checklist -> highlighted citation (UI, ~60 s)

1. Open http://localhost:8000. Chat on the left, PDF.js viewer on the right.
2. Ask: `Как устранить ошибку E-32 на LF-1000? Нужен чек-лист.`
3. The answer is a numbered checklist (JSON-schema structured output) with cautions and tools.
   Live run: 6 steps, tools «Динамометрический ключ, Мегаомметр, Мультиметр», 40 s on a cold
   start (models loading), 10-16 s warm.
4. Click a citation chip (`lf1000-procedures p.1`). The PDF opens on that page and the
   cited rows are outlined (bbox from PyMuPDF, narrowed to the lines that match the answer).

### 2. Diagram question (~20 s)

Ask: `Что обозначено как B1 на схеме «Схема электрическая принципиальная» LF-1000?`
Live answer: B1 is the door-closed sensor, cited on `lf1000-sch-electrical` p.1, the bbox
covering the legend row. 13 s.

### 3. Incremental re-index (CLI, ~15 s)

`python -m techdocs.demo --no-voice` swaps in `data/docs_v2/lf1000-errors.pdf` (one row
changed, one added). Live run: 2 chunks added, 1 removed, 9 kept, 3.6 s. `E-61` is "not
found" before the swap and answered after it; the script then restores v1.

### 4. Voice (ru) (~40 s)

In the UI press the mic button and ask `Что означает код ошибки E-32 на LF-1000?`, or run
`python -m techdocs.demo` which synthesizes the question with Piper and sends it through
Whisper -> RAG (short answer) -> Piper. Live run: transcribed and answered correctly; round
trip 22-54 s because Whisper runs on CPU here (see limitations).

Kazakh voice is wired the same way but does not work end-to-end yet: the Piper kk voice
cannot pronounce Latin codes like `LF-1000`/`E-32`, so Whisper hears garbage (see
`evals/results.md`, voice section).

### Offline variant

`make demo-offline` runs the same scenarios with fake models and a temporary in-memory
index; CI runs it on every push.
