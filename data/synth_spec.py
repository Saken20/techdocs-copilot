"""Synthetic equipment domain (4 models) used by generate.py. Ground truth only: the
runtime must learn the graph from the PDFs, never from this module."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

SEED = 20261218


@dataclass(frozen=True)
class Tri:
    ru: str
    en: str
    kk: str

    def get(self, lang: str) -> str:
        return str(getattr(self, lang))


@dataclass
class Part:
    pn: str
    name: Tri
    assembly: str
    qty: int
    replace_months: int


@dataclass
class Assembly:
    aid: str
    name: Tri
    parts: list[Part] = field(default_factory=list)


@dataclass
class Procedure:
    pid: str
    name: Tri
    assembly: str | None
    steps: list[str]
    cautions: dict[int, str]
    tools: list[str]


@dataclass
class ErrorCode:
    code: str
    fault: Tri
    assembly: str
    part: str  # part number
    procedure: str

    def desc(self, lang: str, part_name: str) -> str:
        return f"{self.fault.get(lang)}: {part_name}"


@dataclass
class Param:
    key: str
    name: Tri
    value: str


@dataclass
class Component:
    label: str
    name: str  # ru
    name_en: str
    conn: str
    pn: str | None = None


@dataclass
class Model:
    mid: str
    slug: str
    prefix: str
    kind: Tri
    assemblies: list[Assembly]
    params: list[Param]
    codes: list[ErrorCode] = field(default_factory=list)
    procedures: list[Procedure] = field(default_factory=list)
    text_facts: dict[str, Tri] = field(default_factory=dict)
    electrical: list[Component] = field(default_factory=list)
    sensors: list[Component] = field(default_factory=list)
    bulletin: dict[str, str] = field(default_factory=dict)

    def part(self, pn: str) -> Part:
        return next(p for a in self.assemblies for p in a.parts if p.pn == pn)

    def asm(self, aid: str) -> Assembly:
        return next(a for a in self.assemblies if a.aid == aid)

    def proc(self, pid: str) -> Procedure:
        return next(p for p in self.procedures if p.pid == pid)

    @property
    def parts(self) -> list[Part]:
        return [p for a in self.assemblies for p in a.parts]


T = Tri
# (assembly name, [part names]) per model; order matters for schematics below
_RAW: dict[str, tuple[Tri, str, list[tuple[Tri, list[Tri]]]]] = {
    "LF-1000": (
        T("Лифт пассажирский", "passenger lift", "жолаушы лифті"),
        "LF",
        [
            (
                T("Привод дверей", "Door drive", "Есік жетегі"),
                [
                    T("Двигатель привода дверей", "Door motor", "Есік қозғалтқышы"),
                    T("Зубчатый ремень дверей", "Door toothed belt", "Есік тісті белдігі"),
                    T("Датчик закрытия дверей", "Door closed sensor", "Есік жабылу датчигі"),
                ],
            ),
            (
                T("Лебёдка", "Traction machine", "Тарту машинасы"),
                [
                    T("Электродвигатель лебёдки", "Hoist motor", "Шығыр қозғалтқышы"),
                    T(
                        "Электромагнитный тормоз",
                        "Electromagnetic brake",
                        "Электромагниттік тежегіш",
                    ),
                    T("Энкодер двигателя", "Motor encoder", "Қозғалтқыш энкодері"),
                ],
            ),
            (
                T("Станция управления", "Control cabinet", "Басқару шкафы"),
                [
                    T("Плата управления", "Main control board", "Басқару платасы"),
                    T("Главный контактор", "Main contactor", "Негізгі контактор"),
                    T("Блок питания 24 В", "24 V power supply", "24 В қуат блогы"),
                ],
            ),
            (
                T("Ловители", "Safety gear", "Ұстағыштар"),
                [
                    T("Ограничитель скорости", "Overspeed governor", "Жылдамдық шектегіші"),
                    T("Выключатель ловителей", "Safety gear switch", "Ұстағыш ажыратқышы"),
                    T("Натяжное устройство", "Governor tension pulley", "Керу құрылғысы"),
                ],
            ),
        ],
    ),
    "ES-30": (
        T("Эскалатор", "escalator", "эскалатор"),
        "ES",
        [
            (
                T("Главный привод", "Main drive", "Негізгі жетек"),
                [
                    T("Приводной двигатель", "Drive motor", "Жетек қозғалтқышы"),
                    T("Редуктор", "Gearbox", "Редуктор"),
                    T("Приводная цепь", "Drive chain", "Жетек шынжыры"),
                ],
            ),
            (
                T("Поручень", "Handrail", "Тұтқа"),
                [
                    T("Лента поручня", "Handrail belt", "Тұтқа таспасы"),
                    T(
                        "Датчик скорости поручня",
                        "Handrail speed sensor",
                        "Тұтқа жылдамдығы датчигі",
                    ),
                    T("Фрикционное колесо", "Friction wheel", "Фрикциялық дөңгелек"),
                ],
            ),
            (
                T("Ступенчатое полотно", "Step band", "Баспалдақ төсемі"),
                [
                    T("Ступень", "Step", "Баспалдақ"),
                    T("Ступенчатая цепь", "Step chain", "Баспалдақ шынжыры"),
                    T("Датчик провисания ступени", "Step sag sensor", "Баспалдақ салбырау датчигі"),
                ],
            ),
            (
                T("Система безопасности", "Safety system", "Қауіпсіздік жүйесі"),
                [
                    T(
                        "Кнопка аварийной остановки",
                        "Emergency stop button",
                        "Апаттық тоқтату түймесі",
                    ),
                    T("Контроллер безопасности", "Safety controller", "Қауіпсіздік контроллері"),
                    T("Датчик гребёнки", "Comb plate switch", "Тарақ датчигі"),
                ],
            ),
        ],
    ),
    "KV-220": (
        T("Компрессор винтовой", "screw compressor", "бұрандалы компрессор"),
        "KV",
        [
            (
                T("Винтовой блок", "Air end", "Бұрандалы блок"),
                [
                    T("Винтовая пара", "Screw rotor pair", "Бұрандалы жұп"),
                    T("Подшипник ротора", "Rotor bearing", "Ротор мойынтірегі"),
                    T("Впускной клапан", "Inlet valve", "Кіріс клапаны"),
                ],
            ),
            (
                T("Система охлаждения", "Cooling system", "Салқындату жүйесі"),
                [
                    T("Вентилятор охладителя", "Cooler fan", "Салқындатқыш желдеткіші"),
                    T("Масляный радиатор", "Oil cooler", "Май радиаторы"),
                    T("Термостатический клапан", "Thermostatic valve", "Термостаттық клапан"),
                ],
            ),
            (
                T("Система смазки", "Lubrication system", "Майлау жүйесі"),
                [
                    T("Масляный фильтр", "Oil filter", "Май сүзгісі"),
                    T("Маслоотделитель", "Oil separator", "Май айырғыш"),
                    T("Датчик давления масла", "Oil pressure sensor", "Май қысымы датчигі"),
                ],
            ),
            (
                T("Блок управления", "Control unit", "Басқару блогы"),
                [
                    T("Контроллер компрессора", "Compressor controller", "Компрессор контроллері"),
                    T(
                        "Датчик температуры нагнетания",
                        "Discharge temperature sensor",
                        "Айдау температурасы датчигі",
                    ),
                    T(
                        "Пускатель звезда-треугольник",
                        "Star-delta starter",
                        "Жұлдыз-үшбұрыш іске қосқышы",
                    ),
                ],
            ),
        ],
    ),
    "KL-500": (
        T("Конвейер ленточный", "belt conveyor", "таспалы конвейер"),
        "KL",
        [
            (
                T("Приводная станция", "Drive station", "Жетек станциясы"),
                [
                    T("Мотор-редуктор", "Gear motor", "Мотор-редуктор"),
                    T("Приводной барабан", "Drive pulley", "Жетек барабаны"),
                    T("Муфта", "Coupling", "Муфта"),
                ],
            ),
            (
                T("Конвейерная лента", "Conveyor belt", "Конвейер таспасы"),
                [
                    T("Лента резинотканевая", "Rubber belt", "Резеңке таспа"),
                    T("Роликоопора", "Idler set", "Роликті тірек"),
                    T("Очиститель ленты", "Belt scraper", "Таспа тазартқышы"),
                ],
            ),
            (
                T("Натяжная станция", "Take-up unit", "Керу станциясы"),
                [
                    T("Натяжной винт", "Take-up screw", "Керу бұрандасы"),
                    T("Хвостовой барабан", "Tail pulley", "Құйрық барабаны"),
                    T("Датчик схода ленты", "Belt misalignment switch", "Таспаның ауытқу датчигі"),
                ],
            ),
            (
                T("Система управления", "Control system", "Басқару жүйесі"),
                [
                    T("Частотный преобразователь", "Frequency inverter", "Жиілік түрлендіргіш"),
                    T("Тросовый выключатель", "Pull-cord switch", "Арқанды ажыратқыш"),
                    T("Датчик скорости ленты", "Belt speed sensor", "Таспа жылдамдығы датчигі"),
                ],
            ),
        ],
    ),
}

_PARAMS: dict[str, list[tuple[str, Tri, str]]] = {
    "LF-1000": [
        ("load", T("Грузоподъёмность", "Rated load", "Жүк көтергіштігі"), "1000 кг"),
        ("speed", T("Номинальная скорость", "Rated speed", "Номиналды жылдамдық"), "1,0 м/с"),
        (
            "supply",
            T("Напряжение питания", "Supply voltage", "Қоректендіру кернеуі"),
            "380 В, 50 Гц",
        ),
        (
            "power",
            T("Мощность двигателя лебёдки", "Hoist motor power", "Шығыр қозғалтқышының қуаты"),
            "7,5 кВт",
        ),
        (
            "stops",
            T(
                "Максимальное число остановок",
                "Maximum number of stops",
                "Аялдамалардың ең көп саны",
            ),
            "16",
        ),
        (
            "trip",
            T("Ток срабатывания защиты", "Protection trip current", "Қорғаныстың іске қосылу тогы"),
            "18 А",
        ),
    ],
    "ES-30": [
        ("width", T("Ширина ступени", "Step width", "Баспалдақ ені"), "1000 мм"),
        ("speed", T("Скорость полотна", "Step band speed", "Төсем жылдамдығы"), "0,5 м/с"),
        ("angle", T("Угол наклона", "Inclination angle", "Көлбеу бұрышы"), "30°"),
        ("power", T("Мощность привода", "Drive power", "Жетек қуаты"), "11 кВт"),
        (
            "supply",
            T("Напряжение питания", "Supply voltage", "Қоректендіру кернеуі"),
            "380 В, 50 Гц",
        ),
        ("capacity", T("Пропускная способность", "Capacity", "Өткізу қабілеті"), "9000 чел/ч"),
    ],
    "KV-220": [
        ("flow", T("Производительность", "Free air delivery", "Өнімділік"), "22 м³/мин"),
        ("pressure", T("Рабочее давление", "Working pressure", "Жұмыс қысымы"), "8 бар"),
        ("power", T("Мощность двигателя", "Motor power", "Қозғалтқыш қуаты"), "132 кВт"),
        ("oil", T("Объём масла", "Oil capacity", "Май көлемі"), "60 л"),
        (
            "tmax",
            T(
                "Максимальная температура нагнетания",
                "Maximum discharge temperature",
                "Айдаудың ең жоғары температурасы",
            ),
            "105 °C",
        ),
        ("noise", T("Уровень шума", "Noise level", "Шу деңгейі"), "72 дБ(А)"),
    ],
    "KL-500": [
        ("width", T("Ширина ленты", "Belt width", "Таспа ені"), "500 мм"),
        ("speed", T("Скорость ленты", "Belt speed", "Таспа жылдамдығы"), "1,6 м/с"),
        ("length", T("Длина конвейера", "Conveyor length", "Конвейер ұзындығы"), "40 м"),
        ("power", T("Мощность привода", "Drive power", "Жетек қуаты"), "15 кВт"),
        ("capacity", T("Производительность", "Throughput", "Өнімділік"), "250 т/ч"),
        ("tension", T("Натяжение ленты", "Belt tension", "Таспа керілуі"), "12 кН"),
    ],
}

FAULTS = [
    T("Перегрев", "Overheating", "Қызып кету"),
    T("Нет сигнала", "No signal", "Сигнал жоқ"),
    T("Превышение тока", "Overcurrent", "Ток шамадан асты"),
    T("Износ выше допустимого", "Excessive wear", "Шамадан тыс тозу"),
    T("Превышено время срабатывания", "Response timeout", "Іске қосылу уақыты асты"),
    T("Пониженное напряжение", "Undervoltage", "Кернеу төмен"),
    T("Заклинивание", "Jamming", "Кептеліп қалу"),
    T("Ошибка калибровки", "Calibration error", "Калибрлеу қатесі"),
]

TOOLS = [
    "Мультиметр",
    "Динамометрический ключ",
    "Набор шестигранников",
    "Щуп",
    "Тахометр",
    "Мегаомметр",
    "Фонарь",
]

# (motor index, controller index, three sensor indices) as (assembly, part) positions
_SCHEMA_MAP: dict[str, tuple[tuple[int, int] | None, tuple[int, int], list[tuple[int, int]]]] = {
    "LF-1000": ((1, 0), (2, 0), [(0, 2), (1, 2), (3, 1)]),
    "ES-30": ((0, 0), (3, 1), [(1, 1), (2, 2), (3, 2)]),
    "KV-220": (None, (3, 0), [(2, 2), (3, 1), (0, 2)]),
    "KL-500": ((0, 0), (3, 0), [(2, 2), (3, 1), (3, 2)]),
}

FAKE_CODES = ["E-07", "E-66", "E-71", "E-84", "E-93", "E-99"]
FAKE_MODELS = ["LF-9000", "ES-90", "KV-750", "KL-1200"]
FAKE_PARTS = [
    T("Модуль Wi-Fi", "Wi-Fi module", "Wi-Fi модулі"),
    T("Солнечная панель", "Solar panel", "Күн панелі"),
    T("Кондиционер кабины", "Cabin air conditioner", "Кабина кондиционері"),
    T("Камера видеонаблюдения", "CCTV camera", "Бейнебақылау камерасы"),
]


def build_models(seed: int = SEED) -> list[Model]:
    rng = random.Random(seed)
    used_pn: set[str] = set()
    models: list[Model] = []
    for mid, (kind, prefix, asms) in _RAW.items():
        slug = mid.lower().replace("-", "")
        assemblies: list[Assembly] = []
        for ai, (aname, pnames) in enumerate(asms, start=1):
            aid = f"{prefix}-A{ai}"
            a = Assembly(aid, aname)
            for pname in pnames:
                pn = f"{prefix}-{rng.randint(1000, 9999)}"
                while pn in used_pn:
                    pn = f"{prefix}-{rng.randint(1000, 9999)}"
                used_pn.add(pn)
                a.parts.append(
                    Part(pn, pname, aid, rng.choice([1, 1, 2, 4]), rng.choice([6, 12, 24, 36]))
                )
            assemblies.append(a)
        params = [Param(k, n, v) for k, n, v in _PARAMS[mid]]
        m = Model(mid, slug, prefix, kind, assemblies, params)
        _add_procedures(m, rng)
        _add_codes(m, rng)
        _add_text_facts(m, rng)
        _add_schematics(m)
        _add_bulletin(m, rng)
        models.append(m)
    return models


def _add_procedures(m: Model, rng: random.Random) -> None:
    for i, a in enumerate(m.assemblies, start=1):
        p1, p2, p3 = a.parts
        torque = rng.choice([12, 18, 25, 40, 55])
        steps = [
            "Отключите питание вводным автоматом QF1 и вывесите табличку «Не включать! "
            "Работают люди».",
            f"Снимите защитный кожух узла «{a.name.ru}».",
            f"Осмотрите деталь «{p1.name.ru}» ({p1.pn}) на наличие повреждений и следов перегрева.",
            f"Проверьте крепление детали «{p2.name.ru}» ({p2.pn}); момент затяжки {torque} Н·м.",
            f"Проверьте работу детали «{p3.name.ru}» ({p3.pn}) в сервисном меню контроллера.",
            "Установите кожух, подайте питание и выполните тестовый пуск; убедитесь, что код "
            "ошибки не повторяется.",
        ]
        m.procedures.append(
            Procedure(
                f"P-{m.prefix}-0{i}",
                T(
                    f"Проверка узла «{a.name.ru}»",
                    f"{a.name.en} inspection",
                    f"«{a.name.kk}» торабын тексеру",
                ),
                a.aid,
                steps,
                {1: "Работы под напряжением запрещены."},
                sorted(rng.sample(TOOLS, 3)),
            )
        )
    m.procedures.append(
        Procedure(
            f"P-{m.prefix}-05",
            T(
                "Ежемесячное техническое обслуживание (ТО-1)",
                "Monthly maintenance (TO-1)",
                "Ай сайынғы техникалық қызмет көрсету (ТҚ-1)",
            ),
            None,
            [
                "Проверьте журнал ошибок контроллера и сбросьте архивные записи.",
                "Очистите узлы от пыли и загрязнений.",
                f"Проверьте натяжение и износ деталей узла «{m.assemblies[0].name.ru}».",
                "Проверьте затяжку клеммных соединений в шкафу управления.",
                "Проверьте срабатывание всех устройств безопасности.",
                "Сделайте запись о выполнении ТО-1 в журнале.",
            ],
            {5: "При отказе устройства безопасности оборудование не запускать."},
            sorted(rng.sample(TOOLS, 3)),
        )
    )
    m.procedures.append(
        Procedure(
            f"P-{m.prefix}-06",
            T(
                "Пуск после длительного простоя",
                "Start-up after a long shutdown",
                "Ұзақ тоқтаудан кейін іске қосу",
            ),
            None,
            [
                "Проверьте сопротивление изоляции двигателя мегаомметром (не менее 1 МОм).",
                "Проверьте отсутствие посторонних предметов в рабочей зоне.",
                "Подайте питание и проверьте индикацию контроллера.",
                "Выполните пробный пуск на холостом ходу в течение 5 минут.",
                "Проверьте отсутствие посторонних шумов и вибрации.",
            ],
            {1: "Измерение выполнять при отключённом питании."},
            ["Мегаомметр", "Фонарь"],
        )
    )


def _add_codes(m: Model, rng: random.Random) -> None:
    nums = rng.sample([n for n in range(10, 60) if n != 32], 7)
    nums = sorted([32, *nums]) if m.mid == "LF-1000" else sorted(rng.sample(range(10, 60), 8))
    slots = [(ai, pi) for ai in range(4) for pi in rng.sample(range(3), 2)]
    faults = list(range(len(FAULTS)))
    rng.shuffle(faults)
    for n, (ai, pi), fi in zip(nums, slots, faults, strict=True):
        a = m.assemblies[ai]
        m.codes.append(
            ErrorCode(f"E-{n:02d}", FAULTS[fi], a.aid, a.parts[pi].pn, f"P-{m.prefix}-0{ai + 1}")
        )


def _add_text_facts(m: Model, rng: random.Random) -> None:
    to1 = rng.choice([30, 45])
    to2 = rng.choice([180, 270, 360])
    warranty = rng.choice([18, 24, 36])
    tmin, tmax = rng.choice([(-10, 40), (5, 40), (-25, 45), (0, 35)])
    m.text_facts = {
        "to1": T(f"{to1} дней", f"{to1} days", f"{to1} күн"),
        "to2": T(f"{to2} дней", f"{to2} days", f"{to2} күн"),
        "warranty": T(f"{warranty} месяцев", f"{warranty} months", f"{warranty} ай"),
        "temp": T(f"от {tmin} до +{tmax} °C", f"{tmin} to +{tmax} °C", f"{tmin}…+{tmax} °C"),
    }


def _add_schematics(m: Model) -> None:
    motor, ctrl, sensors = _SCHEMA_MAP[m.mid]

    def part_at(pos: tuple[int, int]) -> Part:
        return m.assemblies[pos[0]].parts[pos[1]]

    mp = part_at(motor) if motor else None
    cp = part_at(ctrl)
    sp = [part_at(s) for s in sensors]
    m.electrical = [
        Component(
            "QF1", "Вводной автоматический выключатель", "Main circuit breaker", "Сеть 380 В → KM1"
        ),
        Component("F1", "Предохранитель цепи управления", "Control circuit fuse", "QF1 → T1"),
        Component("T1", "Трансформатор 380/24 В", "Transformer 380/24 V", "F1 → A1:PWR"),
        Component("KM1", "Контактор двигателя", "Motor contactor", "QF1 → M1"),
        Component(
            "M1",
            mp.name.ru if mp else "Электродвигатель компрессора",
            mp.name.en if mp else "Compressor motor",
            "KM1 → X1:1-3",
            mp.pn if mp else None,
        ),
        Component("A1", cp.name.ru, cp.name.en, "T1 → X1:4", cp.pn),
        Component("X1", "Клеммник силовой", "Power terminal block", "M1, A1"),
        Component("B1", sp[0].name.ru, sp[0].name.en, "X1:7 → A1:IN1", sp[0].pn),
        Component("B2", sp[1].name.ru, sp[1].name.en, "X1:8 → A1:IN2", sp[1].pn),
    ]
    m.sensors = [
        Component("A1", cp.name.ru, cp.name.en, "X2:1-2 (24 В)", cp.pn),
        Component("B1", sp[0].name.ru, sp[0].name.en, "A1:IN1", sp[0].pn),
        Component("B2", sp[1].name.ru, sp[1].name.en, "A1:IN2", sp[1].pn),
        Component("B3", sp[2].name.ru, sp[2].name.en, "A1:IN3", sp[2].pn),
        Component("HL1", "Сигнальная лампа «Авария»", "Fault indicator lamp", "A1:OUT1"),
        Component("X2", "Клеммник цепей управления", "Control terminal block", "T1 → A1"),
    ]


def _add_bulletin(m: Model, rng: random.Random) -> None:
    code = rng.choice(m.codes)
    old = m.part(code.part)
    s1 = rng.randint(1000, 4000)
    m.bulletin = {
        "sb": f"SB-{m.prefix}-{rng.randint(10, 40)}",
        "code": code.code,
        "part_name": old.name.ru,
        "part_name_kk": old.name.kk,
        "old_pn": old.pn,
        "new_pn": f"{old.pn}-R2",
        "serials": f"{m.prefix}{s1:05d}–{m.prefix}{s1 + rng.randint(200, 900):05d}",
        "deadline": f"{rng.randint(10, 28)}.{rng.randint(1, 12):02d}.2025",
        "lang": "kk" if m.mid == "ES-30" else "ru",
    }
