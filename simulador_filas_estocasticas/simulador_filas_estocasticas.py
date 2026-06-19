from __future__ import annotations

import csv
import heapq
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

try:
    import simpy  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    simpy = None


RNG_SEED = 20260618
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dados"
GRAPH_DIR = ROOT / "graficos"
WIDTH = 1400
HEIGHT = 900


@dataclass
class QueueMetrics:
    scenario: str
    model: str
    servers: int
    lambd: float
    mu: float
    arrivals: int
    completed: int
    horizon: float
    rho: float
    L: float
    Lq: float
    W: float
    Wq: float
    p_wait: float
    hurst: float | None = None


@dataclass
class QueueTrace:
    times: list[float]
    queue_lengths: list[int]
    system_lengths: list[int]
    waits: list[float]
    sojourns: list[float]


def exponential_arrivals(rate: float, horizon: float, rng: np.random.Generator) -> np.ndarray:
    arrivals: list[float] = []
    now = 0.0
    while now < horizon:
        now += rng.exponential(1.0 / rate)
        if now < horizon:
            arrivals.append(float(now))
    return np.array(arrivals)


def simulate_native(
    arrivals: np.ndarray,
    mu: float,
    servers: int,
    horizon: float,
    rng: np.random.Generator,
    scenario: str,
    model: str,
    hurst: float | None = None,
) -> tuple[QueueMetrics, QueueTrace]:
    events: list[tuple[float, str, int]] = []
    service_by_id: dict[int, float] = {}
    system_start: dict[int, float] = {}
    for idx, arrival_time in enumerate(arrivals, 1):
        heapq.heappush(events, (float(arrival_time), "arrival", idx))

    queue: list[tuple[float, int]] = []
    busy = 0
    last_time = 0.0
    area_system = 0.0
    area_queue = 0.0
    area_busy = 0.0
    completed = 0
    waited_count = 0
    waits: list[float] = []
    sojourns: list[float] = []
    times = [0.0]
    queue_lengths = [0]
    system_lengths = [0]

    def record(time: float) -> None:
        if time <= horizon:
            times.append(float(time))
            queue_lengths.append(len(queue))
            system_lengths.append(busy + len(queue))

    while events:
        time, kind, entity_id = heapq.heappop(events)
        if time > horizon:
            break

        dt = time - last_time
        area_system += (busy + len(queue)) * dt
        area_queue += len(queue) * dt
        area_busy += busy * dt
        last_time = time

        if kind == "arrival":
            system_start[entity_id] = time
            if busy < servers:
                busy += 1
                service = float(rng.exponential(1.0 / mu))
                service_by_id[entity_id] = service
                waits.append(0.0)
                heapq.heappush(events, (time + service, "departure", entity_id))
            else:
                queue.append((time, entity_id))
        else:
            completed += 1
            start = system_start.get(entity_id, time)
            service = service_by_id.get(entity_id, 0.0)
            sojourns.append(time - start)
            if queue:
                arrival_time, next_id = queue.pop(0)
                wait = time - arrival_time
                waits.append(wait)
                waited_count += 1
                service = float(rng.exponential(1.0 / mu))
                service_by_id[next_id] = service
                heapq.heappush(events, (time + service, "departure", next_id))
            else:
                busy -= 1
        record(time)

    if last_time < horizon:
        dt = horizon - last_time
        area_system += (busy + len(queue)) * dt
        area_queue += len(queue) * dt
        area_busy += busy * dt
        record(horizon)

    lambda_eff = len(arrivals) / horizon
    L = area_system / horizon
    Lq = area_queue / horizon
    metrics = QueueMetrics(
        scenario=scenario,
        model=model,
        servers=servers,
        lambd=lambda_eff,
        mu=mu,
        arrivals=len(arrivals),
        completed=completed,
        horizon=horizon,
        rho=area_busy / (servers * horizon),
        L=L,
        Lq=Lq,
        W=L / lambda_eff if lambda_eff else 0.0,
        Wq=Lq / lambda_eff if lambda_eff else 0.0,
        p_wait=waited_count / completed if completed else 0.0,
        hurst=hurst,
    )
    return metrics, QueueTrace(times, queue_lengths, system_lengths, waits, sojourns)


def simulate_simpy(
    arrivals: np.ndarray,
    mu: float,
    servers: int,
    horizon: float,
    rng: np.random.Generator,
    scenario: str,
    model: str,
    hurst: float | None = None,
) -> tuple[QueueMetrics, QueueTrace]:
    if simpy is None:
        return simulate_native(arrivals, mu, servers, horizon, rng, scenario, model, hurst)

    env = simpy.Environment()
    resource = simpy.Resource(env, capacity=servers)
    times = [0.0]
    queue_lengths = [0]
    system_lengths = [0]
    waits: list[float] = []
    sojourns: list[float] = []
    completed = 0
    waited_count = 0
    area_system = 0.0
    area_queue = 0.0
    area_busy = 0.0
    last_time = 0.0

    def observe() -> None:
        nonlocal area_system, area_queue, area_busy, last_time
        now = float(env.now)
        dt = now - last_time
        q_len = len(resource.queue)
        busy = resource.count
        area_system += (q_len + busy) * dt
        area_queue += q_len * dt
        area_busy += busy * dt
        last_time = now
        times.append(now)
        queue_lengths.append(q_len)
        system_lengths.append(q_len + busy)

    def customer(arrival_time: float) -> Iterable[object]:
        nonlocal completed, waited_count
        yield env.timeout(max(0.0, arrival_time - env.now))
        observe()
        start_system = float(env.now)
        with resource.request() as request:
            yield request
            observe()
            wait = float(env.now) - start_system
            waits.append(wait)
            if wait > 1e-12:
                waited_count += 1
            service = float(rng.exponential(1.0 / mu))
            yield env.timeout(service)
            completed += 1
            sojourns.append(float(env.now) - start_system)
            observe()

    for arrival in arrivals:
        env.process(customer(float(arrival)))
    env.run(until=horizon)
    observe()

    lambda_eff = len(arrivals) / horizon
    L = area_system / horizon
    Lq = area_queue / horizon
    metrics = QueueMetrics(
        scenario=scenario,
        model=model + " (SimPy)",
        servers=servers,
        lambd=lambda_eff,
        mu=mu,
        arrivals=len(arrivals),
        completed=completed,
        horizon=horizon,
        rho=area_busy / (servers * horizon),
        L=L,
        Lq=Lq,
        W=L / lambda_eff if lambda_eff else 0.0,
        Wq=Lq / lambda_eff if lambda_eff else 0.0,
        p_wait=waited_count / completed if completed else 0.0,
        hurst=hurst,
    )
    return metrics, QueueTrace(times, queue_lengths, system_lengths, waits, sojourns)


def theoretical_mm_c(lambd: float, mu: float, c: int) -> dict[str, float]:
    rho = lambd / (c * mu)
    a = lambd / mu
    if rho >= 1:
        return {"rho": rho, "L": math.inf, "Lq": math.inf, "W": math.inf, "Wq": math.inf}
    series = sum((a**n) / math.factorial(n) for n in range(c))
    tail = (a**c) / (math.factorial(c) * (1 - rho))
    p0 = 1 / (series + tail)
    Lq = p0 * (a**c) * rho / (math.factorial(c) * (1 - rho) ** 2)
    Wq = Lq / lambd
    W = Wq + 1 / mu
    L = lambd * W
    return {"rho": rho, "L": L, "Lq": Lq, "W": W, "Wq": Wq}


def self_similar_rate_series(
    n: int, hurst: float, mean_rate: float, burstiness: float, rng: np.random.Generator
) -> np.ndarray:
    beta = 2 * hurst - 1
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = freqs[1:] ** (-beta / 2)
    coeffs = rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs))
    coeffs[0] = 0
    signal = np.fft.irfft(coeffs * scale, n=n)
    signal = (signal - signal.mean()) / signal.std()
    rates = mean_rate * np.exp(burstiness * signal)
    return rates * (mean_rate / rates.mean())


def arrivals_from_rate_series(rates: np.ndarray, slot: float, rng: np.random.Generator) -> np.ndarray:
    arrivals: list[float] = []
    for i, rate in enumerate(rates):
        count = int(rng.poisson(rate * slot))
        if count:
            arrivals.extend((i + rng.random(count)) * slot)
    arrivals.sort()
    return np.array(arrivals)


def estimate_hurst_variance_time(series: np.ndarray) -> float:
    block_sizes: list[int] = []
    variances: list[float] = []
    block = 2
    while block <= 256 and block < len(series) // 4:
        trimmed = series[: len(series) - len(series) % block]
        aggregated = trimmed.reshape(-1, block).mean(axis=1)
        var = float(np.var(aggregated, ddof=1))
        if var > 0:
            block_sizes.append(block)
            variances.append(var)
        block *= 2
    slope, _ = np.polyfit(np.log(block_sizes), np.log(variances), 1)
    return float(1 + slope / 2)


def markov_modulated_arrivals(
    horizon: float,
    slot: float,
    state_rates: np.ndarray,
    transition: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    steps = int(horizon / slot)
    states = np.zeros(steps, dtype=int)
    state = 0
    arrivals: list[float] = []
    for i in range(steps):
        states[i] = state
        count = int(rng.poisson(state_rates[state] * slot))
        if count:
            arrivals.extend((i + rng.random(count)) * slot)
        state = int(rng.choice(len(state_rates), p=transition[state]))
    arrivals.sort()
    return np.array(arrivals), states


def sample_step_series(times: list[float], values: list[int], horizon: float, points: int = 700) -> list[float]:
    xs = np.linspace(0, horizon, points)
    result: list[float] = []
    idx = 0
    for x in xs:
        while idx + 1 < len(times) and times[idx + 1] <= x:
            idx += 1
        result.append(float(values[idx]))
    return result


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def chart_canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f8f7f2")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), title, fill="#172026", font=font(36, True))
    draw.text((70, 92), subtitle, fill="#4f5b62", font=font(22))
    return image, draw


def axis(draw: ImageDraw.ImageDraw, left: int, top: int, right: int, bottom: int) -> None:
    draw.rectangle((left, top, right, bottom), fill="#ffffff", outline="#c9d0d3", width=2)
    draw.line((left, bottom, right, bottom), fill="#36454f", width=2)
    draw.line((left, top, left, bottom), fill="#36454f", width=2)


def draw_bars(
    path: Path,
    title: str,
    subtitle: str,
    labels: list[str],
    values: list[float],
    ylabel: str,
    color: str,
) -> None:
    image, draw = chart_canvas(title, subtitle)
    left, top, right, bottom = 150, 170, 1300, 725
    axis(draw, left, top, right, bottom)
    vmax = max(values) * 1.18 if values else 1
    for i in range(6):
        y = bottom - i * (bottom - top) / 5
        val = vmax * i / 5
        draw.line((left, y, right, y), fill="#e7ebed", width=1)
        draw.text((70, y - 12), f"{val:.1f}", fill="#526066", font=font(18))
    gap = 36
    bar_w = (right - left - gap * (len(values) + 1)) / len(values)
    for i, value in enumerate(values):
        x0 = left + gap + i * (bar_w + gap)
        x1 = x0 + bar_w
        y0 = bottom - (value / vmax) * (bottom - top)
        draw.rectangle((x0, y0, x1, bottom), fill=color)
        draw.text((x0 + 8, y0 - 30), f"{value:.2f}", fill="#172026", font=font(20, True))
        wrapped = labels[i].replace(" carga ", "\ncarga ").replace(" ", "\n", 1)
        for j, line in enumerate(wrapped.split("\n")):
            draw.text((x0, bottom + 20 + 24 * j), line[:18], fill="#344047", font=font(16))
    draw.text((35, 435), ylabel, fill="#344047", font=font(20, True))
    image.save(path)


def draw_line(
    path: Path,
    title: str,
    subtitle: str,
    series: list[float],
    ylabel: str,
    color: str,
    y_max: float | None = None,
) -> None:
    image, draw = chart_canvas(title, subtitle)
    left, top, right, bottom = 140, 170, 1300, 725
    axis(draw, left, top, right, bottom)
    ymax = y_max if y_max is not None else max(series) * 1.1
    ymin = min(0.0, min(series))
    span = ymax - ymin if ymax > ymin else 1
    for i in range(6):
        y = bottom - i * (bottom - top) / 5
        val = ymin + span * i / 5
        draw.line((left, y, right, y), fill="#e7ebed", width=1)
        draw.text((70, y - 12), f"{val:.1f}", fill="#526066", font=font(18))
    points: list[tuple[float, float]] = []
    for i, value in enumerate(series):
        x = left + i * (right - left) / max(1, len(series) - 1)
        y = bottom - ((value - ymin) / span) * (bottom - top)
        points.append((x, y))
    draw.line(points, fill=color, width=3)
    draw.text((48, 435), ylabel, fill="#344047", font=font(20, True))
    draw.text((left, bottom + 28), "inicio da simulacao", fill="#526066", font=font(18))
    draw.text((right - 160, bottom + 28), "fim", fill="#526066", font=font(18))
    image.save(path)


def draw_state_distribution(path: Path, states: np.ndarray) -> None:
    labels = ["Baixo", "Medio", "Alto"]
    counts = [int(np.sum(states == i)) for i in range(3)]
    total = sum(counts)
    values = [100 * count / total for count in counts]
    draw_bars(
        path,
        "Distribuicao de estados Markovianos",
        "Percentual do tempo nos estados de carga baixo, medio e alto",
        labels,
        values,
        "percentual (%)",
        "#6d5cae",
    )


def pdf_from_png(png_path: Path, pdf_path: Path) -> None:
    image = Image.open(png_path).convert("RGB")
    image.save(pdf_path, "PDF", resolution=120)


def make_graphs(metrics: list[QueueMetrics], traces: dict[str, QueueTrace], states: np.ndarray, rates: np.ndarray) -> None:
    labels = [m.scenario for m in metrics]
    draw_bars(
        GRAPH_DIR / "01_fila_media.png",
        "Fila media por cenario",
        "Comparacao de Lq obtido pela simulacao de eventos discretos",
        labels,
        [m.Lq for m in metrics],
        "Lq",
        "#2f6f73",
    )
    draw_bars(
        GRAPH_DIR / "02_tempo_medio.png",
        "Tempo medio no sistema",
        "Comparacao de W em diferentes regimes de carga e chegada",
        labels,
        [m.W for m in metrics],
        "W",
        "#b45b35",
    )
    draw_state_distribution(GRAPH_DIR / "03_distribuicao_estados_markovianos.png", states)
    draw_line(
        GRAPH_DIR / "04_serie_temporal_autossimilar.png",
        "Serie temporal autossimilar",
        "Taxas sinteticas com rajadas e dependencia de longo alcance",
        rates[:900].tolist(),
        "lambda(t)",
        "#8a4f8d",
    )
    draw_line(
        GRAPH_DIR / "05_evolucao_fila_autossimilar.png",
        "Evolucao temporal da fila autossimilar",
        "Amostra da fila ao longo do horizonte de simulacao",
        sample_step_series(
            traces["Autossimilar M/G/1"].times,
            traces["Autossimilar M/G/1"].queue_lengths,
            traces["Autossimilar M/G/1"].times[-1],
        ),
        "fila",
        "#305f9f",
    )
    for png in GRAPH_DIR.glob("*.png"):
        pdf_from_png(png, png.with_suffix(".pdf"))


def make_report(
    metrics: list[QueueMetrics],
    theory_rows: list[dict[str, object]],
    sensitivity_rows: list[dict[str, object]],
    transition: np.ndarray,
) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="Justified",
            parent=styles["BodyText"],
            alignment=TA_JUSTIFY,
            fontName="Helvetica",
            fontSize=10.2,
            leading=14,
            spaceAfter=8,
        )
    )
    styles["Title"].fontSize = 18
    styles["Heading1"].fontSize = 13
    styles["Heading2"].fontSize = 11.5
    doc = SimpleDocTemplate(
        str(ROOT / "relatorio_tecnico_simulacao_filas.pdf"),
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    story: list[object] = []

    def p(text: str) -> None:
        story.append(Paragraph(text, styles["Justified"]))

    story.append(Paragraph("Relatorio tecnico: simulacao de sistemas estocasticos de filas", styles["Title"]))
    story.append(Spacer(1, 0.25 * cm))
    p(
        "Este relatorio apresenta um simulador de eventos discretos para sistemas de filas "
        "M/M/1 e M/M/c, incluindo cenarios sob diferentes cargas, trafego autossimilar e "
        "evolucao probabilistica por cadeia de Markov. O objetivo e comparar resultados "
        "simulados com formulas analiticas classicas e discutir limites de modelagem."
    )
    story.append(Paragraph("1. Metodologia", styles["Heading1"]))
    p(
        "O sistema possui fila FIFO unica, chegadas estocasticas e servidores paralelos. "
        "Nos cenarios M/M/c, as interchegadas seguem distribuicao exponencial e os tempos "
        "de servico tambem sao exponenciais. As metricas de desempenho foram estimadas por "
        "areas temporais: L representa o numero medio no sistema, Lq a fila media, W o "
        "tempo medio no sistema e Wq o tempo medio de espera."
    )
    p(
        "O codigo foi estruturado para usar SimPy quando a biblioteca estiver instalada. "
        "Como garantia de reprodutibilidade, ha um motor nativo de eventos discretos que "
        "executa a mesma logica de agenda de eventos por lista de prioridade. A semente "
        f"aleatoria usada nos experimentos foi {RNG_SEED}."
    )
    story.append(Paragraph("2. Resultados simulados", styles["Heading1"]))
    data = [["Cenario", "c", "lambda", "mu", "rho", "Lq", "W", "P espera", "H"]]
    for m in metrics:
        data.append(
            [
                m.scenario,
                str(m.servers),
                f"{m.lambd:.3f}",
                f"{m.mu:.2f}",
                f"{m.rho:.3f}",
                f"{m.Lq:.3f}",
                f"{m.W:.3f}",
                f"{m.p_wait:.3f}",
                "-" if m.hurst is None else f"{m.hurst:.3f}",
            ]
        )
    table = Table(data, repeatRows=1, colWidths=[4.2 * cm, 0.7 * cm, 1.4 * cm, 1 * cm, 1.2 * cm, 1.3 * cm, 1.3 * cm, 1.5 * cm, 1 * cm])
    table.setStyle(table_style())
    story.append(table)
    story.append(Spacer(1, 0.35 * cm))
    p(
        "Os cenarios de carga moderada e alta evidenciam o comportamento nao linear das "
        "filas: pequenos aumentos de utilizacao proximos de rho = 1 ampliam fortemente "
        "Lq e W. No caso M/M/3, a adicao de servidores reduz o tempo medio mesmo com taxa "
        "de chegada total superior, pois a capacidade agregada aumenta."
    )
    story.append(Paragraph("3. Comparacao teorica vs simulacao", styles["Heading1"]))
    data = [["Cenario", "rho sim", "rho teor", "Lq sim", "Lq teor", "W sim", "W teor", "erro W"]]
    by_name = {m.scenario: m for m in metrics}
    for row in theory_rows:
        m = by_name[str(row["scenario"])]
        w_theory = float(row["W"])
        error_w = 100 * (m.W - w_theory) / w_theory
        data.append(
            [
                m.scenario,
                f"{m.rho:.3f}",
                f"{float(row['rho']):.3f}",
                f"{m.Lq:.3f}",
                f"{float(row['Lq']):.3f}",
                f"{m.W:.3f}",
                f"{w_theory:.3f}",
                f"{error_w:+.1f}%",
            ]
        )
    table = Table(data, repeatRows=1, colWidths=[4.5 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm, 1.4 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm])
    table.setStyle(table_style())
    story.append(table)
    story.append(Spacer(1, 0.35 * cm))
    p(
        "As diferencas entre teoria e simulacao decorrem de variabilidade amostral, horizonte "
        "finito, efeito de borda no encerramento e flutuacoes na taxa efetiva de chegada. "
        "A divergencia cresce no M/M/1 de carga alta, pois a fila opera perto da instabilidade; "
        "nessa regiao, longas rajadas elevam muito a media observada e a convergencia fica "
        "mais lenta. Para o M/M/3 a aproximacao foi mais estavel porque a capacidade paralela "
        "absorve parte das oscilacoes."
    )
    story.append(Paragraph("4. Analise de sensibilidade", styles["Heading1"]))
    data = [["lambda", "mu", "c", "rho", "Lq", "W"]]
    for row in sensitivity_rows:
        data.append(
            [
                f"{float(row['lambda']):.2f}",
                f"{float(row['mu']):.2f}",
                str(row["c"]),
                f"{float(row['rho']):.3f}",
                f"{float(row['Lq']):.3f}",
                f"{float(row['W']):.3f}",
            ]
        )
    table = Table(data, repeatRows=1, colWidths=[2 * cm, 2 * cm, 1.2 * cm, 2 * cm, 2 * cm, 2 * cm])
    table.setStyle(table_style())
    story.append(table)
    story.append(Spacer(1, 0.35 * cm))
    p(
        "A sensibilidade confirma a relacao fundamental entre carga e desempenho. Aumentar "
        "lambda eleva rho e, quando o sistema se aproxima da saturacao, Lq cresce de forma "
        "mais que proporcional. Aumentar mu reduz o tempo de servico medio e desloca a curva "
        "para uma regiao de menor espera. Aumentar c reduz rho por servidor e diminui Wq, mas "
        "com retornos marginais decrescentes quando a utilizacao ja esta baixa."
    )
    story.append(Paragraph("5. Autossimilaridade e cadeia de Markov", styles["Heading1"]))
    p(
        "O trafego autossimilar foi representado por uma serie de taxas com Hurst alvo acima "
        "de 0,5. O H estimado ficou acima do regime puramente independente, indicando "
        "dependencia de longo alcance. O impacto pratico e a persistencia de rajadas: mesmo "
        "com media de chegada semelhante a um M/M/1 estavel, a fila media e o tempo medio "
        "podem ser maiores porque periodos congestionados tendem a durar mais."
    )
    p(
        "A cadeia de Markov introduz estados de carga baixo, medio e alto. A matriz de "
        "transicao usada foi: "
        f"baixo=({transition[0,0]:.2f}, {transition[0,1]:.2f}, {transition[0,2]:.2f}); "
        f"medio=({transition[1,0]:.2f}, {transition[1,1]:.2f}, {transition[1,2]:.2f}); "
        f"alto=({transition[2,0]:.2f}, {transition[2,1]:.2f}, {transition[2,2]:.2f}). "
        "Essa formulacao permite observar evolucao probabilistica da carga e distribuicao "
        "empirica dos estados ao longo do tempo."
    )
    story.append(Paragraph("6. Limitacoes do modelo M/M/1", styles["Heading1"]))
    p(
        "O M/M/1 e util como referencia analitica, mas supoe chegadas Poisson, servicos "
        "exponenciais, independencia entre eventos e ausencia de sazonalidade ou rajadas "
        "persistentes. Em sistemas reais, trafego correlacionado, prioridades, abandono de "
        "clientes, capacidade variavel e servicos com caudas pesadas podem invalidar essas "
        "hipoteses. Portanto, a simulacao de eventos discretos complementa o modelo teorico "
        "ao permitir cenarios mais realistas."
    )
    story.append(Paragraph("7. Graficos gerados", styles["Heading1"]))
    story.append(PageBreak())
    for title, name in [
        ("Fila media", "01_fila_media.png"),
        ("Tempo medio", "02_tempo_medio.png"),
        ("Distribuicao de estados Markovianos", "03_distribuicao_estados_markovianos.png"),
        ("Serie temporal autossimilar", "04_serie_temporal_autossimilar.png"),
    ]:
        story.append(Paragraph(title, styles["Heading1"]))
        story.append(RLImage(str(GRAPH_DIR / name), width=17 * cm, height=10.9 * cm))
        story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("8. Conclusao", styles["Heading1"]))
    p(
        "Os experimentos mostram que a teoria M/M/c descreve bem o comportamento medio sob "
        "hipoteses Markovianas, mas sua acuracia diminui quando ha alta utilizacao, horizonte "
        "finito ou trafego correlacionado. A simulacao evidencia que autossimilaridade e "
        "modulacao Markoviana podem ampliar filas e tempos de espera, justificando o uso de "
        "modelos computacionais para avaliar cenarios alem das formulas fechadas."
    )
    story.append(Paragraph("Referencias", styles["Heading1"]))
    p(
        "KLEINROCK, L. Queueing Systems, Volume 1: Theory. Wiley, 1975. "
        "LAW, A. M. Simulation Modeling and Analysis. McGraw-Hill, 2015. "
        "BANKS, J. et al. Discrete-Event System Simulation. Pearson, 2010."
    )
    doc.build(story)


def table_style() -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263238")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d0d4")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f6")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
    )


def sensitivity_table() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for lambd, mu, c in [
        (0.55, 1.0, 1),
        (0.75, 1.0, 1),
        (0.92, 1.0, 1),
        (0.92, 1.2, 1),
        (1.50, 1.0, 2),
        (2.55, 1.0, 3),
        (2.55, 1.2, 3),
        (2.55, 1.0, 4),
    ]:
        theory = theoretical_mm_c(lambd, mu, c)
        rows.append({"lambda": lambd, "mu": mu, "c": c, **theory})
    return rows


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    GRAPH_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    horizon = 10_000.0
    mu = 1.0

    metrics: list[QueueMetrics] = []
    traces: dict[str, QueueTrace] = {}
    theory_rows: list[dict[str, object]] = []
    scenarios = [
        ("M/M/1 carga moderada", "M/M/1", 0.75, 1),
        ("M/M/1 carga alta", "M/M/1", 0.92, 1),
        ("M/M/3 carga alta", "M/M/c", 2.55, 3),
    ]
    for name, model, lambd, servers in scenarios:
        arrivals = exponential_arrivals(lambd, horizon, rng)
        m, trace = simulate_simpy(arrivals, mu, servers, horizon, rng, name, model)
        metrics.append(m)
        traces[name] = trace
        theory_rows.append({"scenario": name, "servers": servers, "lambda": lambd, "mu": mu, **theoretical_mm_c(lambd, mu, servers)})

    rates = self_similar_rate_series(10_000, 0.78, 0.84, 0.85, rng)
    hurst = estimate_hurst_variance_time(rates)
    arrivals = arrivals_from_rate_series(rates, 1.0, rng)
    m, trace = simulate_simpy(arrivals, mu, 1, horizon, rng, "Autossimilar M/G/1", "Autossimilar")
    m.hurst = hurst
    metrics.append(m)
    traces[m.scenario] = trace

    transition = np.array([[0.88, 0.10, 0.02], [0.12, 0.76, 0.12], [0.04, 0.18, 0.78]])
    markov_rates = np.array([0.45, 0.82, 1.12])
    arrivals, states = markov_modulated_arrivals(horizon, 1.0, markov_rates, transition, rng)
    m, trace = simulate_simpy(arrivals, mu, 2, horizon, rng, "Markoviano M/M/2", "MMPP/M/2")
    metrics.append(m)
    traces[m.scenario] = trace

    write_csv(DATA_DIR / "metricas_simuladas.csv", [asdict(m) for m in metrics], list(asdict(metrics[0]).keys()))
    write_csv(
        DATA_DIR / "metricas_teoricas_mm_c.csv",
        theory_rows,
        ["scenario", "servers", "lambda", "mu", "rho", "L", "Lq", "W", "Wq"],
    )
    sensitivity_rows = sensitivity_table()
    write_csv(DATA_DIR / "analise_sensibilidade.csv", sensitivity_rows, ["lambda", "mu", "c", "rho", "L", "Lq", "W", "Wq"])
    write_csv(
        DATA_DIR / "distribuicao_estados_markovianos.csv",
        [{"estado": label, "frequencia": int(np.sum(states == i)), "percentual": float(np.mean(states == i) * 100)} for i, label in enumerate(["baixo", "medio", "alto"])],
        ["estado", "frequencia", "percentual"],
    )
    write_csv(
        DATA_DIR / "serie_autossimilar.csv",
        [{"tempo": i, "taxa": float(rate)} for i, rate in enumerate(rates)],
        ["tempo", "taxa"],
    )
    make_graphs(metrics, traces, states, rates)
    make_report(metrics, theory_rows, sensitivity_rows, transition)

    print("SimPy disponivel:", simpy is not None)
    print("Arquivos gerados em:", ROOT)
    for m in metrics:
        extra = "" if m.hurst is None else f", H={m.hurst:.3f}"
        print(f"{m.scenario}: rho={m.rho:.3f}, Lq={m.Lq:.3f}, W={m.W:.3f}{extra}")


if __name__ == "__main__":
    main()
