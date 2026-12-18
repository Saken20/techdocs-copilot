"""Document builders: one function per document type, each returns (pdf bytes, facts)."""

from __future__ import annotations

import math

from synth_render import FONT, FONT_B, MARGIN, PAGE_H, PAGE_W, Fact, Writer
from synth_spec import Component, ErrorCode, Model

Built = tuple[bytes, list[Fact], dict[str, object]]


def lcfirst(s: str) -> str:
    return s[:1].lower() + s[1:] if s[1:2].islower() else s


def code_desc(m: Model, e: ErrorCode, lang: str) -> str:
    return e.desc(lang, lcfirst(m.part(e.part).name.get(lang)))


def code_row_ru(m: Model, e: ErrorCode) -> list[str]:
    p = m.part(e.part)
    return [
        e.code,
        code_desc(m, e, "ru"),
        f"{e.assembly} {m.asm(e.assembly).name.ru}",
        f"{p.name.ru}, {p.pn}",
        e.procedure,
    ]


def manual(m: Model) -> Built:
    w = Writer(f"{m.slug}-manual", f"{m.mid}. Руководство по эксплуатации")
    tf = m.text_facts
    w.heading(f"{m.kind.ru} {m.mid}. Руководство по эксплуатации", 16)
    w.heading("1. Общие сведения", 12)
    w.para(
        f"{m.kind.ru} {m.mid} предназначен для эксплуатации на объектах промышленного и "
        "гражданского назначения. Настоящее руководство содержит технические характеристики, "
        "требования безопасности и порядок технического обслуживания."
    )
    w.heading("2. Состав оборудования", 12)
    for a in m.assemblies:
        parts = "; ".join(f"{p.name.ru} ({p.pn})" for p in a.parts)
        w.para(
            f"{a.aid} — узел «{a.name.ru}»: {parts}.",
            key=f"asm:{a.aid}",
            anchor=a.aid,
            model=m.mid,
            assembly=a.aid,
        )
    w.heading("3. Технические характеристики", 12)
    w.table(
        ["Параметр", "Значение"],
        [[p.name.ru, p.value] for p in m.params],
        [3, 2],
        keys=[f"param:{p.key}" for p in m.params],
        anchors=[p.value for p in m.params],
    )
    w.heading("4. Условия эксплуатации", 12)
    w.para(
        f"Эксплуатация {m.mid} допускается при температуре окружающего воздуха "
        f"{tf['temp'].ru} и относительной влажности не более 80 %.",
        key="text:temp",
        anchor=tf["temp"].ru.split()[1],
    )
    w.heading("5. Меры безопасности", 12)
    w.para(
        "К обслуживанию допускается персонал, прошедший обучение и имеющий группу по "
        "электробезопасности не ниже III. Перед началом работ отключите питание вводным "
        "автоматом QF1 и примите меры против ошибочного включения."
    )
    w.heading("6. Техническое обслуживание", 12)
    w.para(
        f"Техническое обслуживание ТО-1 проводится каждые {tf['to1'].ru} по процедуре "
        f"P-{m.prefix}-05.",
        key="text:to1",
        anchor=tf["to1"].ru,
    )
    w.para(
        f"Техническое обслуживание ТО-2 проводится каждые {tf['to2'].ru} и включает "
        "проверку всех узлов по процедурам раздела «Процедуры ТО».",
        key="text:to2",
        anchor=tf["to2"].ru,
    )
    w.heading("7. Гарантия", 12)
    w.para(
        f"Гарантийный срок на {m.mid} составляет {tf['warranty'].ru} с даты ввода в "
        "эксплуатацию при соблюдении требований настоящего руководства.",
        key="text:warranty",
        anchor=tf["warranty"].ru,
    )
    return w.save(), w.facts, {"lang": "ru", "kind": "manual"}


def errors(m: Model, *, v2: bool = False) -> Built:
    w = Writer(f"{m.slug}-errors", f"{m.mid}. Коды ошибок")
    codes = list(m.codes)
    if v2:
        codes = _v2_codes(m)
    w.heading(f"{m.mid}. Таблица кодов ошибок", 16)
    w.para(
        "Код ошибки отображается на дисплее контроллера и сохраняется в журнале событий. "
        "Для каждого кода указан узел, вероятная неисправная деталь и процедура проверки."
    )
    w.table(
        ["Код", "Описание", "Узел", "Деталь, кат. №", "Процедура"],
        [code_row_ru(m, e) for e in codes],
        [1, 3.2, 2.2, 3, 1.4],
        keys=[f"code:{e.code}" for e in codes],
        metas=[
            {
                "model": m.mid,
                "code": e.code,
                "part": e.part,
                "assembly": e.assembly,
                "procedure": e.procedure,
            }
            for e in codes
        ],
    )
    w.new_page()
    w.heading("Сброс ошибок", 12)
    w.para(
        "После устранения неисправности сбросьте код ошибки в сервисном меню контроллера "
        "(пункт «Журнал» → «Сброс»). Если код повторяется более трёх раз в течение суток, "
        "оборудование выводится из эксплуатации до выяснения причины.",
        key="text:reset",
        anchor="Сброс",
    )
    w.para("Коды, не указанные в таблице, являются резервными и в данной модели не используются.")
    return w.save(), w.facts, {"lang": "ru", "kind": "errors"}


def _v2_codes(m: Model) -> list[ErrorCode]:
    from synth_spec import FAULTS

    codes = list(m.codes)
    e = codes[1]
    codes[1] = ErrorCode(
        e.code, FAULTS[(FAULTS.index(e.fault) + 3) % len(FAULTS)], e.assembly, e.part, e.procedure
    )
    a = m.assemblies[3]
    codes.append(ErrorCode("E-61", FAULTS[2], a.aid, a.parts[0].pn, f"P-{m.prefix}-04"))
    return codes


def parts(m: Model) -> Built:
    w = Writer(f"{m.slug}-parts", f"{m.mid}. Каталог запасных частей")
    w.heading(f"{m.mid}. Каталог запасных частей", 16)
    w.para(
        "Детали заказываются по номеру каталога. Интервал замены указан для нормальных "
        "условий эксплуатации."
    )
    rows, keys, metas = [], [], []
    for a in m.assemblies:
        for p in a.parts:
            rows.append(
                [p.pn, p.name.ru, f"{a.aid} {a.name.ru}", str(p.qty), str(p.replace_months)]
            )
            keys.append(f"part:{p.pn}")
            metas.append({"model": m.mid, "part": p.pn, "assembly": a.aid})
    w.table(
        ["Кат. №", "Наименование", "Узел", "Кол-во", "Замена, мес"],
        rows,
        [1.6, 3.4, 3, 1, 1.2],
        keys=keys,
        metas=metas,
    )
    return w.save(), w.facts, {"lang": "ru", "kind": "parts"}


def procedures(m: Model) -> Built:
    w = Writer(f"{m.slug}-procedures", f"{m.mid}. Процедуры технического обслуживания")
    w.heading(f"{m.mid}. Процедуры технического обслуживания", 16)
    for p in m.procedures:
        est = 60 + sum(12 * (1 + len(s) // 85) + 3 for s in p.steps) + 14 * len(p.cautions)
        w.ensure(est)
        top = w.y
        w.heading(f"{p.pid}. {p.name.ru}", 12)
        w.para("Инструмент: " + ", ".join(p.tools) + ".", size=9)
        for i, s in enumerate(p.steps, start=1):
            w.para(f"{i}. {s}", indent=8)
            if i in p.cautions:
                w.para(f"Внимание: {p.cautions[i]}", size=9, indent=20, bold=True)
        w.fact(
            f"proc:{p.pid}",
            "procedure",
            MARGIN,
            top,
            PAGE_W - MARGIN,
            w.y,
            p.pid,
            " ".join(p.steps),
            model=m.mid,
            procedure=p.pid,
            assembly=p.assembly,
        )
        w.space(6)
    return w.save(), w.facts, {"lang": "ru", "kind": "procedures"}


def guide(m: Model, lang: str) -> Built:
    if lang == "kk":
        w = Writer(f"{m.slug}-guide-kk", f"{m.mid} — қысқаша нұсқаулық")
        w.heading(f"{m.mid} — қысқаша нұсқаулық", 16)
        w.para(f"Бұл нұсқаулық {m.kind.kk} {m.mid} қызмет көрсету инженерлеріне арналған.")
        w.heading("Қате кодтары", 12)
        hdr, act = ["Код", "Сипаттама", "Әрекет"], "процедурасын орындаңыз"
    else:
        w = Writer(f"{m.slug}-guide-en", f"{m.mid} Quick Reference")
        w.heading(f"{m.mid} Quick Reference", 16)
        w.para(f"This guide is intended for service engineers of the {m.kind.en} {m.mid}.")
        w.heading("Error codes", 12)
        hdr, act = ["Code", "Description", "Action"], "Follow procedure"
    rows = [
        [
            e.code,
            code_desc(m, e, lang),
            f"{e.procedure} {act}" if lang == "kk" else f"{act} {e.procedure}",
        ]
        for e in m.codes
    ]
    w.table(
        hdr,
        rows,
        [1, 4, 3],
        keys=[f"code:{e.code}" for e in m.codes],
        metas=[{"model": m.mid, "code": e.code} for e in m.codes],
    )
    if lang == "en":
        w.heading("Key specifications", 12)
        w.table(
            ["Parameter", "Value"],
            [[p.name.en, p.value] for p in m.params],
            [3, 2],
            keys=[f"param:{p.key}" for p in m.params],
            anchors=[p.value for p in m.params],
        )
        w.heading("Safety", 12)
        w.para("Always switch off the main breaker QF1 and lock it out before opening covers.")
    else:
        w.heading("Қауіпсіздік", 12)
        w.para("Қақпақтарды ашпас бұрын QF1 негізгі автоматын өшіріп, бұғаттаңыз.")
    return w.save(), w.facts, {"lang": lang, "kind": "guide"}


# ------------------------------------------------------------------ schematics


def _box(
    w: Writer,
    c: Component,
    x: float,
    top: float,
    bw: float = 130,
    bh: float = 52,
    key_prefix: str = "comp",
) -> None:
    cv = w.c
    cv.setFillGray(1)
    cv.setLineWidth(1.2)
    cv.rect(x, top - bh, bw, bh, stroke=1, fill=1)
    cv.setFillGray(0)
    cv.setFont(FONT_B, 10)
    cv.drawString(x + 5, top - 13, c.label)
    cv.setFont(FONT, 7)
    for i, ln in enumerate(w._lines(c.name, 7, bw - 10)[:3]):
        cv.drawString(x + 5, top - 25 - i * 8.5, ln)
    w.fact(
        f"{key_prefix}:{c.label}",
        "diagram_component",
        x,
        top,
        x + bw,
        top - bh,
        c.label,
        f"{c.label} — {c.name}",
        label=c.label,
        pn=c.pn,
        conn=c.conn,
    )


def _frame(w: Writer, code: str, title: str) -> None:
    cv = w.c
    cv.setLineWidth(1.5)
    cv.rect(MARGIN - 10, 300, PAGE_W - 2 * MARGIN + 20, PAGE_H - 340, stroke=1, fill=0)
    cv.setLineWidth(0.8)
    cv.rect(PAGE_W - MARGIN - 190, 300, 200, 34, stroke=1, fill=0)
    cv.setFont(FONT_B, 8)
    cv.drawString(PAGE_W - MARGIN - 184, 322, code)
    cv.setFont(FONT, 7)
    cv.drawString(PAGE_W - MARGIN - 184, 310, title[:48])


def _wire(w: Writer, a: tuple[float, float], b: tuple[float, float]) -> None:
    cv = w.c
    cv.setLineWidth(0.9)
    mx = (a[0] + b[0]) / 2
    p = cv.beginPath()
    p.moveTo(*a)
    p.lineTo(mx, a[1])
    p.lineTo(mx, b[1])
    p.lineTo(*b)
    cv.drawPath(p, stroke=1, fill=0)


def _legend(w: Writer, comps: list[Component]) -> None:
    w.y = 290
    w.table(
        ["Обозн.", "Наименование", "Подключение", "Кат. №"],
        [[c.label, c.name, c.conn, c.pn or "—"] for c in comps],
        [1, 4, 2.6, 1.6],
        keys=[f"legend:{c.label}" for c in comps],
        kind="legend_row",
        metas=[{"label": c.label, "pn": c.pn} for c in comps],
    )


def schematic_electrical(m: Model) -> Built:
    code = f"{m.prefix}-SCH-E"
    w = Writer(f"{m.slug}-sch-electrical", f"{m.mid}. Схема электрическая принципиальная")
    w.heading(f"{m.mid}. Схема электрическая принципиальная ({code})", 13)
    comps = {c.label: c for c in m.electrical}
    grid = [["QF1", "F1", "T1"], ["KM1", "X1", "A1"], ["M1", "B1", "B2"]]
    xs, tops = [70.0, 232.0, 395.0], [720.0, 600.0, 480.0]
    pos = {lab: (xs[ci], tops[ri]) for ri, row in enumerate(grid) for ci, lab in enumerate(row)}

    def centre(lab: str) -> tuple[float, float]:
        x, t = pos[lab]
        return x + 65, t - 26

    for a, b in [
        ("QF1", "F1"),
        ("F1", "T1"),
        ("T1", "A1"),
        ("QF1", "KM1"),
        ("KM1", "M1"),
        ("M1", "X1"),
        ("X1", "A1"),
        ("B1", "A1"),
        ("B2", "A1"),
    ]:
        _wire(w, centre(a), centre(b))
    for lab, (x, t) in pos.items():
        _box(w, comps[lab], x, t)
    _frame(w, code, "Схема электрическая принципиальная")
    _legend(w, m.electrical)
    return w.save(), w.facts, {"lang": "ru", "kind": "schematic", "schematic": code}


def schematic_sensors(m: Model) -> Built:
    code = f"{m.prefix}-SCH-S"
    w = Writer(f"{m.slug}-sch-sensors", f"{m.mid}. Схема подключения датчиков")
    w.heading(f"{m.mid}. Схема подключения датчиков ({code})", 13)
    comps = {c.label: c for c in m.sensors}
    pos = {
        "X2": (232.0, 730.0),
        "A1": (232.0, 600.0),
        "B1": (60.0, 690.0),
        "B2": (60.0, 590.0),
        "B3": (60.0, 490.0),
        "HL1": (405.0, 600.0),
    }

    def centre(lab: str) -> tuple[float, float]:
        x, t = pos[lab]
        return x + 65, t - 26

    for s in ("X2", "B1", "B2", "B3", "HL1"):
        _wire(w, centre(s), centre("A1"))
    for lab, (x, t) in pos.items():
        _box(w, comps[lab], x, t)
    _frame(w, code, "Схема подключения датчиков")
    _legend(w, m.sensors)
    return w.save(), w.facts, {"lang": "ru", "kind": "schematic", "schematic": code}


def schematic_assembly(m: Model) -> Built:
    a = m.assemblies[0]
    code = f"{m.prefix}-SCH-{a.aid.split('-')[1]}"
    w = Writer(f"{m.slug}-sch-assembly", f"{m.mid}. Сборочная схема узла «{a.name.ru}»")
    w.heading(f"{m.mid}. Сборочная схема узла «{a.name.ru}» ({code})", 13)
    cv = w.c
    cv.setLineWidth(1.4)
    shapes = [  # (kind, x, y, w, h) in reportlab coords
        ("rect", 120.0, 520.0, 200.0, 140.0),
        ("circle", 420.0, 600.0, 55.0, 55.0),
        ("rect", 300.0, 430.0, 160.0, 40.0),
        ("rect", 100.0, 420.0, 70.0, 50.0),
    ]
    callouts = [(90.0, 690.0), (500.0, 700.0), (500.0, 400.0), (80.0, 380.0)]
    kit = f"{m.prefix}-KIT-{a.aid.split('-')[1]}"
    items = [(p.name.ru, p.pn, str(p.qty)) for p in a.parts] + [("Крепёжный комплект", kit, "1")]
    for i, ((kind, x, y, sw, sh), (cx, cy), (name, pn, _q)) in enumerate(
        zip(shapes, callouts, items, strict=True), start=1
    ):
        if kind == "circle":
            cv.circle(x, y, sw, stroke=1, fill=0)
            cv.circle(x, y, 12, stroke=1, fill=0)
            box = (x - sw, y + sw, x + sw, y - sw)
            tx, ty = x + sw * math.cos(0.8), y + sw * math.sin(0.8)
        else:
            cv.rect(x, y, sw, sh, stroke=1, fill=0)
            box = (x, y + sh, x + sw, y)
            tx, ty = x + sw / 2, y + sh / 2
        cv.setLineWidth(0.6)
        cv.line(cx, cy, tx, ty)
        cv.setLineWidth(1.4)
        cv.circle(cx, cy, 10, stroke=1, fill=0)
        cv.setFont(FONT_B, 10)
        cv.drawCentredString(cx, cy - 3.5, str(i))
        x0, x1 = min(box[0], cx - 10), max(box[2], cx + 10)
        top, bottom = max(box[1], cy + 10), min(box[3], cy - 10)
        w.fact(
            f"pos:{i}",
            "diagram_component",
            x0,
            top,
            x1,
            bottom,
            str(i),
            f"поз. {i} — {name}",
            label=f"поз. {i}",
            pn=pn,
        )
    _frame(w, code, f"Сборочная схема узла «{a.name.ru}»")
    w.y = 290
    w.table(
        ["Поз.", "Наименование", "Кат. №", "Кол-во"],
        [[str(i), n, pn, q] for i, (n, pn, q) in enumerate(items, start=1)],
        [0.8, 4, 2, 1],
        keys=[f"legend:pos{i}" for i in range(1, len(items) + 1)],
        kind="legend_row",
        metas=[{"label": f"поз. {i}", "pn": it[1]} for i, it in enumerate(items, start=1)],
    )
    return (
        w.save(),
        w.facts,
        {"lang": "ru", "kind": "schematic", "schematic": code, "assembly": a.aid},
    )


# ------------------------------------------------------------------ scans (pre-raster)


def bulletin(m: Model) -> Built:
    b = m.bulletin
    w = Writer(f"{m.slug}-bulletin", f"Сервисный бюллетень {b['sb']}", scanned=True)
    if b["lang"] == "kk":
        w.heading(f"Сервистік бюллетень {b['sb']}", 16)
        w.para("Шығарылған күні: 05.02.2025")
        w.para(
            f"Қолданылу аясы: {m.kind.kk} {m.mid}, зауыттық нөмірлері {b['serials']}.",
            key="sb:scope",
            anchor=b["serials"][:7],
        )
        w.para(
            f"Себебі: «{b['part_name_kk']}» ({b['old_pn']}) бөлшегі істен шығуы мүмкін, "
            f"{b['code']} қате коды шығады.",
            key="sb:cause",
            anchor=b["code"],
        )
        w.para(
            f"Қажетті әрекет: {b['old_pn']} бөлшегін жаңа редакциядағы {b['new_pn']} "
            "бөлшегіне ауыстыру.",
            key="sb:action",
            anchor=b["new_pn"],
        )
        w.para(f"Орындау мерзімі: {b['deadline']} дейін.", key="sb:deadline", anchor=b["deadline"])
        w.para("Орындалғаны туралы белгіні жабдық төлқұжатына енгізіңіз.")
    else:
        w.heading(f"Сервисный бюллетень {b['sb']}", 16)
        w.para("Дата выпуска: 05.02.2025")
        w.para(
            f"Распространяется на: {m.kind.ru} {m.mid}, заводские номера {b['serials']}.",
            key="sb:scope",
            anchor=b["serials"][:7],
        )
        w.para(
            f"Причина: возможен отказ детали «{b['part_name']}» ({b['old_pn']}), "
            f"сопровождающийся кодом ошибки {b['code']}.",
            key="sb:cause",
            anchor=b["code"],
        )
        w.para(
            f"Требуемое действие: заменить деталь {b['old_pn']} на деталь новой редакции "
            f"{b['new_pn']}.",
            key="sb:action",
            anchor=b["new_pn"],
        )
        w.para(f"Срок выполнения: до {b['deadline']}.", key="sb:deadline", anchor=b["deadline"])
        w.para("Отметку о выполнении внести в паспорт оборудования.")
    return w.save(), w.facts, {"lang": b["lang"], "kind": "bulletin"}


FORM_FIELDS: dict[str, tuple[str, str, list[tuple[str, str, str]]]] = {
    "lf1000-passport": (
        "LF-1000",
        "Паспорт лифта LF-1000 (копия)",
        [
            ("serial", "Заводской номер", "LF01234"),
            ("made", "Дата изготовления", "14.03.2023"),
            ("stops", "Число остановок на объекте", "9"),
            ("inspection", "Дата технического освидетельствования", "21.04.2024"),
            ("maker", "Изготовитель", "ТОО «Синтетик Лифт» (вымышленное)"),
        ],
    ),
    "kv220-commissioning": (
        "KV-220",
        "Акт пусконаладочных работ KV-220 (копия)",
        [
            ("set_pressure", "Давление настройки", "7,5 бар"),
            ("test_temp", "Температура нагнетания при испытании", "88 °C"),
            ("insulation", "Сопротивление изоляции двигателя", "120 МОм"),
            ("date", "Дата пуска", "02.09.2024"),
        ],
    ),
}


def form_scan(doc_id: str) -> Built:
    mid, title, fields = FORM_FIELDS[doc_id]
    w = Writer(doc_id, title, scanned=True)
    w.heading(title, 16)
    w.table(
        ["Поле", "Значение"],
        [[n, v] for _k, n, v in fields],
        [3, 3],
        keys=[f"field:{k}" for k, _n, _v in fields],
        anchors=[v for _k, _n, v in fields],
        size=10,
    )
    w.para("Копия верна. Подпись ответственного лица: ____________")
    return w.save(), w.facts, {"lang": "ru", "kind": "form", "model": mid}


__all__ = ["FONT", "PAGE_H"]
