"""Eval questions from the synthetic spec. Splits are by *template*: dev templates and test
templates differ in phrasing, and each intent's facts are partitioned so a fact asked in dev
is never asked in test with the same intent."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from synth_docs import FORM_FIELDS, code_desc
from synth_render import Fact
from synth_spec import FAKE_CODES, FAKE_MODELS, FAKE_PARTS, Model

Fmt = Callable[[Any], str | None]
Tpl = tuple[str, str, Fmt]  # (template id, lang, formatter -> None if not applicable)
MANUAL_REVIEW_N = 30


@dataclass
class Intent:
    name: str
    category: str
    items: list[Any]
    n_dev: int
    dev: list[Tpl]
    test: list[Tpl]
    gold: Callable[[Any], list[str]]
    answer: Callable[[Any, str], tuple[str, list[str]]]  # (reference answer, must_include)


def _nums(s: str) -> list[str]:
    return re.findall(r"[-+]?\d+(?:,\d+)?", s)


SCH = {
    "electrical": ("Схема электрическая принципиальная", "electrical schematic", "electrical"),
    "sensors": ("Схема подключения датчиков", "sensor wiring diagram", "sensors"),
}

TXT_Q: dict[str, dict[str, str]] = {
    "ru_a": {
        "to1": "Как часто проводится ТО-1 для {mid}?",
        "to2": "С какой периодичностью выполняется ТО-2 на {mid}?",
        "warranty": "Какой гарантийный срок у {mid}?",
        "temp": "При какой температуре окружающего воздуха можно эксплуатировать {mid}?",
    },
    "kk_a": {
        "to1": "{mid} үшін ТҚ-1 қаншалықты жиі жүргізіледі?",
        "to2": "{mid} үшін ТҚ-2 қанша күн сайын жүргізіледі?",
        "warranty": "{mid} кепілдік мерзімі қандай?",
        "temp": "{mid} қандай температурада пайдаланылады?",
    },
    "ru_b": {
        "to1": "Периодичность ТО-1 для {mid}?",
        "to2": "Через сколько дней проводят ТО-2 ({mid})?",
        "warranty": "Сколько месяцев действует гарантия на {mid}?",
        "temp": "Допустимый температурный диапазон эксплуатации {mid}?",
    },
    "en_b": {
        "to1": "How often is TO-1 maintenance performed on the {mid}?",
        "to2": "What is the TO-2 maintenance interval for the {mid}?",
        "warranty": "What is the warranty period of the {mid}?",
        "temp": "What ambient temperature range is allowed for the {mid}?",
    },
}

SCAN_Q: dict[str, dict[str, str]] = {
    "ru_a": {
        "scope": "На какие заводские номера распространяется сервисный бюллетень {sb}?",
        "cause": "С каким кодом ошибки связан бюллетень {sb}?",
        "action": "Какую деталь нужно установить по бюллетеню {sb}?",
        "deadline": "До какого срока нужно выполнить бюллетень {sb}?",
        "field": "Какое значение поля «{field}» в документе «{title}»?",
    },
    "ru_b": {
        "scope": "Какие серийные номера {mid} затрагивает бюллетень {sb}?",
        "cause": "Какую ошибку устраняет сервисный бюллетень {sb} для {mid}?",
        "action": "На какой каталожный номер менять деталь по бюллетеню {sb}?",
        "deadline": "Каков срок выполнения сервисного бюллетеня {sb}?",
        "field": "{title}: что указано в поле «{field}»?",
    },
    "en_b": {
        "scope": "Which {mid} serial numbers are affected by bulletin {sb}?",
        "cause": "Which error code is service bulletin {sb} about?",
        "action": "What replacement part number does bulletin {sb} require?",
        "deadline": "What is the deadline for bulletin {sb}?",
    },
    "kk_b": {
        "scope": "{sb} бюллетені қандай зауыттық нөмірлерге қолданылады?",
        "cause": "{sb} бюллетені қай қате кодына қатысты?",
        "action": "{sb} бюллетені бойынша қандай бөлшек орнату керек?",
        "deadline": "{sb} бюллетенін орындау мерзімі қашан?",
    },
}


def _txt_fmt(variant: str) -> Fmt:
    return lambda it: TXT_Q[variant][it[1]].format(mid=it[0].mid)


def _scan_fmt(variant: str) -> Fmt:
    def fmt(it: Any) -> str | None:
        m, key, extra = it
        tpl = SCAN_Q[variant].get("field" if key.startswith("field:") else key)
        if tpl is None:
            return None
        return tpl.format(
            mid=m.mid if m else extra["mid"],
            sb=m.bulletin["sb"] if m else "",
            field=extra.get("field", ""),
            title=extra.get("title", ""),
        )

    return fmt


def _intents(models: list[Model], rng: random.Random) -> list[Intent]:
    codes = [(m, e) for m in models for e in m.codes]
    parts = [(m, p) for m in models for p in m.parts]
    params = [(m, p) for m in models for p in m.params]
    texts = [(m, k) for m in models for k in ("to1", "to2", "warranty", "temp")]
    procs = [(m, p) for m in models for p in m.procedures]
    comps = [
        (m, s, c)
        for m in models
        for s, cs in (("electrical", m.electrical), ("sensors", m.sensors))
        for c in cs
    ]
    pos = [(m, i) for m in models for i in range(1, 5)]
    scans: list[tuple[Model | None, str, dict[str, str]]] = [
        (m, k, {}) for m in models for k in ("scope", "cause", "action", "deadline")
    ]
    for doc_id, (mid, title, fields) in FORM_FIELDS.items():
        scans += [
            (
                None,
                f"field:{k}",
                {"doc": doc_id, "mid": mid, "title": title, "field": n, "value": v},
            )
            for k, n, v in fields
        ]
    asms = [(m, a) for m in models for a in m.assemblies]
    part_codes = [(m, p) for m, p in parts if any(e.part == p.pn for e in m.codes)]

    def err_gold(m: Model, code: str) -> list[str]:
        return [f"{m.slug}-{d}#code:{code}" for d in ("errors", "guide-kk", "guide-en")]

    def kit(m: Model, i: int) -> tuple[str, str]:
        a = m.assemblies[0]
        if i <= 3:
            return a.parts[i - 1].name.ru, a.parts[i - 1].pn
        return "Крепёжный комплект", f"{m.prefix}-KIT-{a.aid.split('-')[1]}"

    def comp_answer(it: Any, tid: str) -> tuple[str, list[str]]:
        _m, _s, c = it
        ans = f"{c.label} — {c.name}; подключение: {c.conn}" + (f"; кат. № {c.pn}" if c.pn else "")
        if "conn" in tid:
            return ans, [t for t in re.findall(r"[A-Z]+\d*:[A-Z]*\d+", c.conn)][:1]
        return ans, [c.pn] if c.pn else []

    def proc_answer(it: Any, _t: str) -> tuple[str, list[str]]:
        m, p = it
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(p.steps, start=1))
        return f"{p.pid}. {p.name.ru}\n{steps}", re.findall(
            rf"{m.prefix}-\d{{4}}", " ".join(p.steps)
        )

    def scan_gold(it: Any) -> list[str]:
        m, key, extra = it
        return [f"{extra['doc']}#{key}"] if m is None else [f"{m.slug}-bulletin#sb:{key}"]

    def scan_answer(it: Any, _t: str) -> tuple[str, list[str]]:
        m, key, extra = it
        if m is None:
            return f"{extra['field']}: {extra['value']}", [extra["value"].split()[0]]
        b = m.bulletin
        val = {
            "scope": b["serials"],
            "cause": b["code"],
            "action": b["new_pn"],
            "deadline": b["deadline"],
        }[key]
        return f"{b['sb']}: {val}", [val.split("–")[0]]

    return [
        Intent(
            "error_meaning",
            "table",
            codes,
            12,
            [
                (
                    "err_ru_a",
                    "ru",
                    lambda it: f"Что означает код ошибки {it[1].code} на {it[0].mid}?",
                ),
                (
                    "err_kk_a",
                    "kk",
                    lambda it: f"{it[0].mid} жабдығында {it[1].code} қатесі нені білдіреді?",
                ),
                (
                    "err_en_a",
                    "en",
                    lambda it: f"What does error code {it[1].code} mean on the {it[0].mid}?",
                ),
            ],
            [
                (
                    "err_ru_b",
                    "ru",
                    lambda it: f"{it[0].mid} показывает ошибку {it[1].code}. В чём неисправность?",
                ),
                (
                    "err_en_b",
                    "en",
                    lambda it: f"The {it[0].mid} controller shows {it[1].code}. What is the fault?",
                ),
                (
                    "err_kk_b",
                    "kk",
                    lambda it: f"{it[1].code} коды {it[0].mid} үшін қандай ақауды көрсетеді?",
                ),
            ],
            lambda it: err_gold(it[0], it[1].code),
            lambda it, t: (
                f"{it[1].code}: {code_desc(it[0], it[1], 'ru')} "
                f"({it[0].part(it[1].part).pn}); процедура {it[1].procedure}",
                [it[1].fault.get(t.split("_")[1])],
            ),
        ),
        Intent(
            "part_number",
            "table",
            rng.sample(parts, 24),
            9,
            [
                (
                    "pn_ru_a",
                    "ru",
                    lambda it: (
                        f"Какой каталожный номер у детали «{it[1].name.ru}» для {it[0].mid}?"
                    ),
                ),
                (
                    "pn_kk_a",
                    "kk",
                    lambda it: (
                        f"{it[0].mid} үшін «{it[1].name.kk}» бөлшегінің каталог нөмірі қандай?"
                    ),
                ),
            ],
            [
                (
                    "pn_ru_b",
                    "ru",
                    lambda it: f"Подскажи номер по каталогу: {it[1].name.ru}, модель {it[0].mid}.",
                ),
                (
                    "pn_en_b",
                    "en",
                    lambda it: (
                        f"What is the part number of the {it[1].name.en} for the {it[0].mid}?"
                    ),
                ),
            ],
            lambda it: [
                f"{it[0].slug}-parts#part:{it[1].pn}",
                f"{it[0].slug}-manual#asm:{it[1].assembly}",
            ],
            lambda it, _t: (f"{it[1].name.ru}: {it[1].pn}", [it[1].pn]),
        ),
        Intent(
            "parameter",
            "table",
            params,
            8,
            [
                (
                    "prm_ru_a",
                    "ru",
                    lambda it: f"Какое значение параметра «{it[1].name.ru}» у {it[0].mid}?",
                )
            ],
            [
                (
                    "prm_en_b",
                    "en",
                    lambda it: f"What is the {it[1].name.en.lower()} of the {it[0].mid}?",
                ),
                ("prm_ru_b", "ru", lambda it: f"{it[1].name.ru} для {it[0].mid} — сколько?"),
                ("prm_kk_b", "kk", lambda it: f"{it[0].mid} үшін «{it[1].name.kk}» мәні қандай?"),
            ],
            lambda it: [
                f"{it[0].slug}-manual#param:{it[1].key}",
                f"{it[0].slug}-guide-en#param:{it[1].key}",
            ],
            lambda it, _t: (f"{it[1].name.ru}: {it[1].value}", _nums(it[1].value)[:1]),
        ),
        Intent(
            "text_fact",
            "text",
            texts,
            6,
            [(f"txt_{v}", v[:2], _txt_fmt(v)) for v in ("ru_a", "kk_a")],
            [(f"txt_{v}", v[:2], _txt_fmt(v)) for v in ("ru_b", "en_b")],
            lambda it: [f"{it[0].slug}-manual#text:{it[1]}"],
            lambda it, _t: (it[0].text_facts[it[1]].ru, _nums(it[0].text_facts[it[1]].ru)),
        ),
        Intent(
            "procedure",
            "procedure",
            procs,
            9,
            [
                (
                    "proc_ru_a",
                    "ru",
                    lambda it: f"Как выполнить процедуру «{it[1].name.ru}» на {it[0].mid}?",
                ),
                ("proc_kk_a", "kk", lambda it: f"{it[0].mid}: «{it[1].name.kk}» қалай орындалады?"),
            ],
            [
                (
                    "proc_ru_b",
                    "ru",
                    lambda it: f"Дай пошаговую инструкцию: {it[1].name.ru} ({it[0].mid}).",
                ),
                (
                    "proc_en_b",
                    "en",
                    lambda it: (
                        f"Give me step-by-step instructions for {it[1].name.en} on the {it[0].mid}."
                    ),
                ),
            ],
            lambda it: [f"{it[0].slug}-procedures#proc:{it[1].pid}"],
            proc_answer,
        ),
        Intent(
            "error_fix",
            "procedure",
            rng.sample(codes, 12),
            4,
            [("fix_ru_a", "ru", lambda it: f"Что делать при ошибке {it[1].code} на {it[0].mid}?")],
            [
                (
                    "fix_ru_b",
                    "ru",
                    lambda it: f"Как устранить ошибку {it[1].code} на {it[0].mid}? Нужен чек-лист.",
                ),
                (
                    "fix_en_b",
                    "en",
                    lambda it: (
                        f"How do I fix error {it[1].code} on the {it[0].mid}? Give me a checklist."
                    ),
                ),
            ],
            lambda it: [
                *err_gold(it[0], it[1].code),
                f"{it[0].slug}-procedures#proc:{it[1].procedure}",
            ],
            lambda it, t: (
                proc_answer((it[0], it[0].proc(it[1].procedure)), t)[0],
                [it[1].procedure],
            ),
        ),
        Intent(
            "diagram_component",
            "diagram",
            rng.sample(comps, 28),
            10,
            [
                (
                    "dia_ru_a",
                    "ru",
                    lambda it: (
                        f"Что обозначено как {it[2].label} на схеме «{SCH[it[1]][0]}» {it[0].mid}?"
                    ),
                ),
                (
                    "dia_conn_ru_a",
                    "ru",
                    lambda it: (
                        f"Куда подключён элемент {it[2].label} на схеме «{SCH[it[1]][0]}» {it[0].mid}?"
                    ),
                ),
            ],
            [
                (
                    "dia_ru_b",
                    "ru",
                    lambda it: (
                        f"На схеме «{SCH[it[1]][0]}» модели {it[0].mid} есть элемент {it[2].label}. Что это за элемент?"
                    ),
                ),
                (
                    "dia_en_b",
                    "en",
                    lambda it: (
                        f"On the {it[0].mid} {SCH[it[1]][1]}, what is component {it[2].label}?"
                    ),
                ),
                (
                    "dia_conn_ru_b",
                    "ru",
                    lambda it: (
                        f"К какой клемме или входу подключается {it[2].label} ({it[0].mid}, {SCH[it[1]][0].lower()})?"
                    ),
                ),
            ],
            lambda it: [
                f"{it[0].slug}-sch-{it[1]}#comp:{it[2].label}",
                f"{it[0].slug}-sch-{it[1]}#legend:{it[2].label}",
            ],
            comp_answer,
        ),
        Intent(
            "diagram_position",
            "diagram",
            pos,
            6,
            [
                (
                    "pos_ru_a",
                    "ru",
                    lambda it: (
                        f"Какая деталь показана под позицией {it[1]} на сборочной схеме узла «{it[0].assemblies[0].name.ru}» {it[0].mid}?"
                    ),
                )
            ],
            [
                (
                    "pos_ru_b",
                    "ru",
                    lambda it: (
                        f"Сборочная схема узла «{it[0].assemblies[0].name.ru}» ({it[0].mid}): что за деталь на позиции {it[1]} и её каталожный номер?"
                    ),
                ),
                (
                    "pos_en_b",
                    "en",
                    lambda it: (
                        f"On the {it[0].mid} {it[0].assemblies[0].name.en.lower()} assembly drawing, which part is item {it[1]}?"
                    ),
                ),
            ],
            lambda it: [
                f"{it[0].slug}-sch-assembly#pos:{it[1]}",
                f"{it[0].slug}-sch-assembly#legend:pos{it[1]}",
            ],
            lambda it, _t: (
                f"поз. {it[1]} — {kit(it[0], it[1])[0]} ({kit(it[0], it[1])[1]})",
                [kit(it[0], it[1])[1]],
            ),
        ),
        Intent(
            "scan",
            "scan",
            scans,
            9,
            [("scan_ru_a", "ru", _scan_fmt("ru_a"))],
            [
                ("scan_ru_b", "ru", _scan_fmt("ru_b")),
                ("scan_en_b", "en", _scan_fmt("en_b")),
                ("scan_kk_b", "kk", _scan_fmt("kk_b")),
            ],
            scan_gold,
            scan_answer,
        ),
        Intent(
            "graph_assembly_codes",
            "graph",
            asms,
            6,
            [
                (
                    "g_codes_ru_a",
                    "ru",
                    lambda it: (
                        f"Какие коды ошибок связаны с узлом «{it[1].name.ru}» модели {it[0].mid}?"
                    ),
                ),
                (
                    "g_codes_kk_a",
                    "kk",
                    lambda it: (
                        f"{it[0].mid} моделінің «{it[1].name.kk}» торабына қандай қате кодтары қатысты?"
                    ),
                ),
            ],
            [
                (
                    "g_codes_ru_b",
                    "ru",
                    lambda it: (
                        f"Перечисли все ошибки {it[0].mid}, которые относятся к узлу «{it[1].name.ru}»."
                    ),
                ),
                (
                    "g_codes_en_b",
                    "en",
                    lambda it: (
                        f"Which error codes of the {it[0].mid} are related to the {it[1].name.en.lower()}?"
                    ),
                ),
            ],
            lambda it: [
                g for e in it[0].codes if e.assembly == it[1].aid for g in err_gold(it[0], e.code)
            ],
            lambda it, _t: (
                ", ".join(e.code for e in it[0].codes if e.assembly == it[1].aid),
                [e.code for e in it[0].codes if e.assembly == it[1].aid],
            ),
        ),
        Intent(
            "graph_assembly_parts",
            "graph",
            asms,
            6,
            [
                (
                    "g_parts_ru_a",
                    "ru",
                    lambda it: f"Из каких деталей состоит узел «{it[1].name.ru}» у {it[0].mid}?",
                )
            ],
            [
                (
                    "g_parts_ru_b",
                    "ru",
                    lambda it: (
                        f"Какие запчасти входят в узел «{it[1].name.ru}» ({it[0].mid})? Нужны каталожные номера."
                    ),
                ),
                (
                    "g_parts_en_b",
                    "en",
                    lambda it: (
                        f"List the parts of the {it[0].mid} {it[1].name.en.lower()} with part numbers."
                    ),
                ),
            ],
            lambda it: [
                f"{it[0].slug}-manual#asm:{it[1].aid}",
                *[f"{it[0].slug}-parts#part:{p.pn}" for p in it[1].parts],
            ],
            lambda it, _t: (
                "; ".join(f"{p.name.ru} {p.pn}" for p in it[1].parts),
                [p.pn for p in it[1].parts],
            ),
        ),
        Intent(
            "graph_part_codes",
            "graph",
            rng.sample(part_codes, 12),
            4,
            [
                (
                    "g_pc_ru_a",
                    "ru",
                    lambda it: (
                        f"Какие коды ошибок может вызвать неисправность детали «{it[1].name.ru}» ({it[0].mid})?"
                    ),
                )
            ],
            [
                (
                    "g_pc_ru_b",
                    "ru",
                    lambda it: (
                        f"Деталь {it[1].pn} ({it[0].mid}): при каких ошибках её нужно проверить?"
                    ),
                ),
                (
                    "g_pc_en_b",
                    "en",
                    lambda it: (
                        f"Which {it[0].mid} error codes point to the {it[1].name.en.lower()}?"
                    ),
                ),
            ],
            lambda it: [
                g for e in it[0].codes if e.part == it[1].pn for g in err_gold(it[0], e.code)
            ],
            lambda it, _t: (
                ", ".join(e.code for e in it[0].codes if e.part == it[1].pn),
                [e.code for e in it[0].codes if e.part == it[1].pn],
            ),
        ),
    ]


def _unanswerable(models: list[Model], rng: random.Random) -> list[tuple[str, str, str, str]]:
    """(template, lang, split, text)."""

    def m() -> Model:
        return rng.choice(models)

    tpls: list[tuple[str, str, str, Callable[[], str]]] = [
        (
            "na_code_ru_a",
            "ru",
            "dev",
            lambda: f"Что означает код ошибки {rng.choice(FAKE_CODES)} на {m().mid}?",
        ),
        (
            "na_model_kk_a",
            "kk",
            "dev",
            lambda: f"{rng.choice(FAKE_MODELS)} моделінің жүк көтергіштігі қандай?",
        ),
        (
            "na_price_en_a",
            "en",
            "dev",
            lambda: (
                lambda mm: (
                    f"What is the price of the {rng.choice(mm.parts).name.en.lower()} for the {mm.mid}?"
                )
            )(m()),
        ),
        (
            "na_code_en_b",
            "en",
            "test",
            lambda: f"What does error {rng.choice(FAKE_CODES)} mean on the {m().mid}?",
        ),
        (
            "na_part_ru_b",
            "ru",
            "test",
            lambda: f"Какой каталожный номер у детали «{rng.choice(FAKE_PARTS).ru}» для {m().mid}?",
        ),
        (
            "na_model_ru_b",
            "ru",
            "test",
            lambda: f"Какова номинальная скорость модели {rng.choice(FAKE_MODELS)}?",
        ),
        (
            "na_phone_ru_b",
            "ru",
            "test",
            lambda: f"Какой телефон горячей линии сервисной службы {m().mid}?",
        ),
        (
            "na_part_kk_b",
            "kk",
            "test",
            lambda: f"{m().mid} үшін «{rng.choice(FAKE_PARTS).kk}» бөлшегінің нөмірі қандай?",
        ),
        (
            "na_firmware_en_b",
            "en",
            "test",
            lambda: f"How do I update the firmware of the {m().mid} over Wi-Fi?",
        ),
    ]
    out: list[tuple[str, str, str, str]] = []
    for tid, lang, split, fn in tpls:
        seen: set[str] = set()
        while len(seen) < 4:
            seen.add(fn())
        out += [(tid, lang, split, t) for t in sorted(seen)]
    return out


def build_questions(models: list[Model], facts: dict[str, Fact], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 1)
    rows: list[dict[str, Any]] = []
    for intent in _intents(models, rng):
        items = list(intent.items)
        rng.shuffle(items)
        for idx, it in enumerate(items):
            split = "dev" if idx < intent.n_dev else "test"
            tpls = intent.dev if split == "dev" else intent.test
            for k in range(len(tpls)):
                tid, lang, fmt = tpls[(idx + k) % len(tpls)]
                text = fmt(it)
                if text is not None:
                    break
            assert text is not None
            gold_ids = intent.gold(it)
            missing = [g for g in gold_ids if g not in facts]
            assert not missing, (intent.name, missing)
            answer, must = intent.answer(it, tid)
            rows.append(
                {
                    "question": text,
                    "lang": lang,
                    "category": intent.category,
                    "intent": intent.name,
                    "template": tid,
                    "split": split,
                    "answerable": True,
                    "model": it[0].mid if it[0] is not None else it[2]["mid"],
                    "gold": [
                        {
                            "fact_id": g,
                            "doc_id": facts[g].doc_id,
                            "page": facts[g].page,
                            "bbox": [round(v, 2) for v in facts[g].bbox],
                        }
                        for g in gold_ids
                    ],
                    "answer": answer,
                    "must_include": [s for s in must if s],
                }
            )
    for tid, lang, split, text in _unanswerable(models, rng):
        rows.append(
            {
                "question": text,
                "lang": lang,
                "category": "unanswerable",
                "intent": "unanswerable",
                "template": tid,
                "split": split,
                "answerable": False,
                "model": None,
                "gold": [],
                "answer": "Не найдено в документации.",
                "must_include": [],
            }
        )
    # 30 test questions for human review, stratified by category
    by_cat: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r["split"] == "test":
            by_cat.setdefault(r["category"], []).append(i)
    for v in by_cat.values():
        rng.shuffle(v)
    picked: list[int] = []
    while len(picked) < MANUAL_REVIEW_N:
        for v in by_cat.values():
            if v and len(picked) < MANUAL_REVIEW_N:
                picked.append(v.pop())
    for i, r in enumerate(rows):
        r["manual_review"] = i in picked
        r["id"] = f"q{i + 1:04d}"
    return [{"id": r.pop("id"), **r} for r in rows]
