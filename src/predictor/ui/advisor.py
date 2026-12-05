"""HTML for the sandbox yield report and played coupons. Read-only."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from html import escape

from predictor.services.advisor.domain import LiveProgress
from predictor.services.advisor.played import PlayedCouponView, PlayedLegView
from predictor.services.advisor.report import (
    BookLine,
    PairYield,
    StrategyChart,
    YieldReport,
)
from predictor.services.live_board import REFRESH_SECONDS
from predictor.ui.live_board import (
    _LIVE_CSS,
    _REFRESH_SCRIPT,
    _img,
    _live_nav,
    render_bets_hit_chart,
    render_bets_saldo_chart,
)

_PERIODS = (
    ("all", "Wszystko"),
    ("regulation", "Regulamin"),
    ("extra_time", "Dogrywka"),
)

_KIND_FILTERS = (
    ("all", "Wszystkie"),
    ("baseline", "Baseline"),
    ("llm", "LLM"),
)

_PROGRESS_LABEL = {
    LiveProgress.HIT: "Spełniony",
    LiveProgress.OPEN: "Jeszcze nie",
    LiveProgress.LOST: "Przegrany",
    LiveProgress.VOID: "Nieważny",
    LiveProgress.UNKNOWN: "Nieznany",
}

_REASON_LABEL = {
    "favorite_pressure": "ciśnienie faworyta",
    "high_shot_volume": "dużo strzałów",
    "low_tempo": "niskie tempo",
    "red_card": "czerwona kartka",
    "odd_too_low": "kurs za niski",
    "late_minute": "późna minuta",
    "short_favorite": "bardzo krótki faworyt",
    "weak_favorite": "słaby faworyt",
}

# Tiny extras on top of live-board CSS — same tokens, same card chrome.
_COUPONS_CSS = """
  .coupon-filters {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0 0 16px;
  }
  .coupon-filters a {
    color: var(--muted);
    text-decoration: none;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid transparent;
    font-size: 0.85rem;
  }
  .coupon-filters a:hover { color: var(--text); }
  .coupon-filters a.active {
    color: var(--text);
    border-color: var(--line);
    background: var(--card);
  }
  .league h2 {
    justify-content: flex-start;
    flex-wrap: wrap;
    gap: 8px 10px;
  }
  .league h2 .coupon-sub {
    text-transform: none;
    letter-spacing: 0;
    font-weight: 500;
    color: var(--muted);
  }
  .league h2 .sandbox-coupon {
    position: static;
    margin-left: auto;
  }
  .sandbox-coupon.hit {
    color: var(--live);
    border-color: rgba(63, 185, 80, 0.45);
    background: rgba(63, 185, 80, 0.12);
  }
  .sandbox-coupon.open {
    color: var(--text);
    border-color: var(--line);
    background: rgba(255, 255, 255, 0.06);
  }
  .sandbox-coupon.lost,
  .sandbox-coupon.void,
  .sandbox-coupon.unknown {
    color: var(--red);
    border-color: rgba(248, 81, 73, 0.45);
    background: rgba(248, 81, 73, 0.1);
  }
  .entry-score {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .coupon-arg {
    margin: 8px 0 0;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--line);
    background: rgba(255, 255, 255, 0.03);
    color: var(--text);
    font-size: 0.8rem;
    line-height: 1.35;
  }
  .coupon-arg .arg-reasons {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 0 0 6px;
  }
  .coupon-arg .arg-reasons span {
    color: var(--muted);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.72rem;
  }
  .coupon-arg .arg-meta {
    margin: 6px 0 0;
    color: var(--muted);
    font-size: 0.72rem;
    font-variant-numeric: tabular-nums;
  }
  .play-form {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: end;
    margin: 8px 0 16px;
  }
  .play-form input[type="text"], .play-form input:not([type="hidden"]) {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 6px 8px;
  }
  .warn { color: #f2cc60; }
"""
_CHART_CSS = """
  :root {
    --card: #161b22;
    --line: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
  }
  .charts {
    display: grid;
    grid-template-columns: 1fr;
    gap: 16px;
    margin: 8px 0 28px;
  }
  @media (min-width: 960px) {
    .charts { grid-template-columns: 1fr 1fr; }
  }
  .chart-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px 14px 8px;
  }
  .chart-card h2 {
    margin: 0 0 8px;
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text);
  }
  .chart-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    margin: 0 0 8px;
    font-size: 0.72rem;
    color: var(--muted);
  }
  .chart-legend span {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .chart-legend i {
    width: 12px;
    height: 3px;
    border-radius: 1px;
    display: inline-block;
  }
  .chart-empty {
    color: var(--muted);
    font-size: 0.85rem;
    padding: 24px 8px;
    text-align: center;
  }
  .chart-card svg {
    width: 100%;
    height: auto;
    display: block;
  }
  .chart-block h3 {
    margin: 24px 0 8px;
    font-size: 1rem;
    font-weight: 600;
  }
"""


def render_yield_report(report: YieldReport) -> str:
    rows = "".join(_book_row(line) for line in report.books)
    pairs = "".join(_pair_row(pair) for pair in report.pairs)
    charts = "".join(_strategy_charts(chart) for chart in report.charts)
    if not report.books:
        rows = '<tr><td colspan="9">Brak strategii piaskownicy.</td></tr>'
    if not report.pairs:
        pairs = (
            '<tr><td colspan="7">Brak reguły bazowej albo drugiej strategii.</td></tr>'
        )
    if not charts:
        charts = "<p>Za mało kuponów na wykresy.</p>"
    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="utf-8">
  <title>Raport piaskownicy</title>
  <style>
    body {{ margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
      background: #0d1117; color: #e6edf3; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }}
    a {{ color: #58a6ff; }}
    nav {{ display: flex; gap: 16px; margin: 16px 0 24px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 8px 0 28px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #30363d; }}
    th {{ color: #8b949e; font-weight: 600; }}
    p {{ color: #8b949e; }}
    {_CHART_CSS}
  </style>
</head>
<body>
<main>
  <p><a href="/live/next-goal">Następny gol</a>
    · <a href="/advisor/coupons">Kupony</a>
    · <a href="/advisor/recommendations">Rekomendacje</a>
    · <a href="/advisor/strategies">Strategie</a>
    · <a href="/advisor/browse">Tabele</a></p>
  <h1>Raport piaskownicy</h1>
  {_play_line(report)}
  <p>Yield netto to zysk po podatku zapisanym na kuponie, podzielony przez stawki
  kuponów wygranych i przegranych. Kupon nieważny oddaje stawkę i nie wchodzi
  do yieldu. Średni kurs to średnia arytmetyczna kursu łącznego kuponów
  wygranych i przegranych. Saldo odejmuje też stawki otwartych kuponów.
  SOLO to kupony z jedną nogą, AKO to kupony z co najmniej dwiema nogami
  o kursie każdej co najmniej 1,20. Udział AKO to ich stawka w obrocie.</p>
  <nav>{_period_nav(report.period)}</nav>
  <h2>Portfele</h2>
  <table>
    <thead>
      <tr>
        <th>Strategia</th><th>Kupony</th><th>Trafienia</th><th>Trafność</th>
        <th>Śr. kurs</th><th>Stawka</th><th>Zysk netto</th>
        <th>Yield netto</th><th>Saldo</th>
        <th>SOLO</th><th>AKO</th><th>Udział AKO</th>
      </tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
  <h2>Wykresy</h2>
  <p>Saldo i skuteczność narastająco, w tej samej formie co na stronie zakładów.</p>
  {charts}
  <h2>Te same mecze</h2>
  <p>Porównanie obejmuje mecze, na których obie strony mają rozliczony kupon
  z jednym zdarzeniem. Kupon łączony zostaje w portfelu i nie wchodzi tutaj.</p>
  <table>
    <thead>
      <tr>
        <th>Baseline</th><th>Strategia</th><th>Mecze</th>
        <th>Trafienia baseline</th><th>Trafienia strategii</th>
        <th>Yield baseline</th><th>Yield strategii</th>
      </tr>
    </thead>
    <tbody>{pairs}</tbody>
  </table>
</main>
</body>
</html>
"""


def _play_line(report: YieldReport) -> str:
    play = report.play
    if play is None:
        return ""
    share = play.skipped_share()
    shown = "—" if share is None else format(share, "f")
    return (
        "<h2>Zagranie sandbox-llm</h2>"
        f"<p>Oczekuje {play.pending}. Zagrałem {play.played}. "
        f"Nie zagrałem {play.not_played}. Odsetek niezagranych {shown}. "
        "Yield i saldo powyżej liczą tylko księgę wirtualną.</p>"
    )


def render_played_coupons(
    coupons: Sequence[PlayedCouponView],
    *,
    kind: str,
    limit: int = 50,
    notice: str = "",
) -> str:
    """Live list shaped like /live/next-goal: league sections + match cards."""
    body = "".join(_coupon_section(item) for item in coupons)
    if not body:
        body = '<p class="empty">Brak zagranych kuponów.</p>'
    count = len(coupons)
    noun = "kupon" if count == 1 else "kupony" if count < 5 else "kuponów"
    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Zagrane kupony</title>
<style>
{_LIVE_CSS}
{_COUPONS_CSS}
</style>
</head>
<body>
<header>
  <h1><span class="dot" aria-hidden="true"></span> Zagrane kupony</h1>
  <div class="header-meta">
    {_live_nav("coupons")}
    <p class="sub">{count} {noun} · odświeżanie co {REFRESH_SECONDS} s ·
      podgląd Over N+0.5, bez rozliczenia</p>
  </div>
</header>
<main>
  <nav class="coupon-filters" aria-label="Filtr">{_kind_nav(kind, limit)}</nav>
  {"" if not notice else f'<p class="warn">{escape(notice)}</p>'}
  {body}
</main>
{_REFRESH_SCRIPT}
</body>
</html>
"""


def _kind_nav(active: str, limit: int) -> str:
    links: list[str] = []
    for key, label in _KIND_FILTERS:
        query: list[str] = []
        if key != "all":
            query.append(f"kind={key}")
        if limit != 50:
            query.append(f"limit={int(limit)}")
        href = "/advisor/coupons"
        if query:
            href = f"{href}?{'&'.join(query)}"
        cls = ' class="active"' if key == active else ""
        links.append(f'<a href="{href}"{cls}>{escape(label)}</a>')
    return "".join(links)


def _coupon_section(coupon: PlayedCouponView) -> str:
    when = "—" if coupon.placed_at is None else coupon.placed_at.strftime("%H:%M UTC")
    odd = _odd(coupon.combined_odd)
    mode = "piaskownica" if coupon.mode == "sandbox" else "rekomendacja"
    title = _section_title(coupon)
    progress = _PROGRESS_LABEL[coupon.progress]
    legs = "".join(_leg_match(leg) for leg in coupon.legs)
    return f"""
<section class="league">
  <h2>
    <span>{escape(title)}</span>
    <span class="coupon-sub">
      · {mode} · {escape(coupon.status)} · stawka {_money(coupon.stake)}
      · kurs {odd} · {escape(when)}
    </span>
    <span class="sandbox-coupon {coupon.progress.value}">{escape(progress)}</span>
  </h2>
  {legs}
  {_play_form(coupon)}
</section>
"""


def _play_form(coupon: PlayedCouponView) -> str:
    if coupon.play_status is None:
        return ""
    if coupon.play_status == "played":
        return '<p class="coupon-sub">Zagrane na koncie.</p>'
    if coupon.play_status == "not_played":
        return '<p class="coupon-sub">Oznaczone jako niezagrane.</p>'
    odd = "" if coupon.combined_odd is None else format(coupon.combined_odd, "f")
    stake = format(coupon.stake, "f")
    played = f"/advisor/sandbox/{coupon.id}/played"
    missed = f"/advisor/sandbox/{coupon.id}/not-played"
    return (
        f'<form class="play-form" method="post" action="{played}">'
        '<input type="hidden" name="back" value="coupons">'
        f'<label>Kurs łączny <input name="combined" value="{escape(odd)}"></label>'
        f'<label>Stawka <input name="stake" value="{escape(stake)}"></label>'
        '<button type="submit">Zagrałem</button></form>'
        f'<form class="play-form" method="post" action="{missed}">'
        '<input type="hidden" name="back" value="coupons">'
        '<button type="submit">Nie zagrałem</button></form>'
    )


def _section_title(coupon: PlayedCouponView) -> str:
    if len(coupon.legs) == 1:
        leg = coupon.legs[0]
        place = " · ".join(part for part in (leg.country, leg.league) if part)
        if place:
            return place.upper()
    return coupon.strategy.upper()


def _leg_match(leg: PlayedLegView) -> str:
    home = escape(leg.home)
    away = escape(leg.away)
    score = "–" if leg.score_now is None else f"{leg.score_now[0]}–{leg.score_now[1]}"
    score_bet = f"{leg.score_at_bet[0]}–{leg.score_at_bet[1]}"
    status = escape(leg.status_short or "—")
    clock = "—" if leg.elapsed is None else f"{leg.elapsed}'"
    period = "regulamin" if leg.period == "regulation" else "dogrywka"
    place = " · ".join(part for part in (leg.country, leg.league) if part) or "—"
    return f"""
<article class="match" data-fixture-id="{leg.fixture_id}">
  <a class="match-link" href="/live/match/{leg.fixture_id}">
  <div class="headline">
    <div class="team home">
      {_img(leg.home_logo, leg.home)}
      <div class="team-text">
        <span class="name">{home}</span>
        <span class="team-odd entry-score">wejście {escape(score_bet)}</span>
      </div>
    </div>
    <div class="scoreblock">
      <div class="score">{escape(score)}</div>
      <div class="meta">
        <span class="clock">{escape(clock)}</span>
        <span class="status">{status}</span>
      </div>
    </div>
    <div class="team away">
      {_img(leg.away_logo, leg.away)}
      <div class="team-text">
        <span class="name">{away}</span>
      </div>
    </div>
  </div>
  <p class="facts">{escape(place)} · {escape(period)}</p>
  <p class="next-goal">
    <span class="ng-label">Over {leg.n}+0.5</span>
    <span class="ng-odd">{_odd(leg.odd)}</span>
    <span class="ng-team">przy wejściu {escape(score_bet)}</span>
  </p>
  </a>
  {_leg_argument(leg)}
</article>
"""


def _leg_argument(leg: PlayedLegView) -> str:
    if not leg.rationale and not leg.reasons:
        return ""
    chips = "".join(
        f"<span>{escape(_REASON_LABEL.get(code, code))}</span>" for code in leg.reasons
    )
    reasons = f'<div class="arg-reasons">{chips}</div>' if chips else ""
    text = ""
    if leg.rationale:
        text = f"<div>{escape(leg.rationale)}</div>"
    meta_parts: list[str] = []
    if leg.estimated_probability is not None:
        meta_parts.append(f"p {_pct_share(leg.estimated_probability)}")
    if leg.confidence is not None:
        meta_parts.append(f"pewność {_pct_share(leg.confidence)}")
    meta = f'<p class="arg-meta">{" · ".join(meta_parts)}</p>' if meta_parts else ""
    return f'<div class="coupon-arg">{reasons}{text}{meta}</div>'


def _pct_share(value: Decimal) -> str:
    return f"{(value * Decimal(100)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def _strategy_charts(chart: StrategyChart) -> str:
    bets = list(chart.points)
    return (
        f'<section class="chart-block">'
        f"<h3>{escape(chart.name)}</h3>"
        f'<div class="charts">'
        f"{render_bets_saldo_chart(bets)}"
        f"{render_bets_hit_chart(bets)}"
        f"</div></section>"
    )


def _period_nav(active: str) -> str:
    links: list[str] = []
    for key, label in _PERIODS:
        href = "/advisor/report" if key == "all" else f"/advisor/report?period={key}"
        if key == active:
            links.append(f"<strong>{label}</strong>")
        else:
            links.append(f'<a href="{href}">{label}</a>')
    return "".join(links)


def _book_row(line: BookLine) -> str:
    return (
        "<tr>"
        f"<td>{escape(line.name)}</td>"
        f"<td>{line.played}</td>"
        f"<td>{line.hits}</td>"
        f"<td>{_pct(line.hit_rate)}</td>"
        f"<td>{_odd(line.avg_odd)}</td>"
        f"<td>{_money(line.stakes)}</td>"
        f"<td>{_money(line.net_pnl)}</td>"
        f"<td>{_pct(line.yield_net)}</td>"
        f"<td>{_money(line.balance)}</td>"
        f"<td>{line.solo_count}</td>"
        f"<td>{line.ako_count}</td>"
        f"<td>{_pct(line.ako_share)}</td>"
        "</tr>"
    )


def _pair_row(pair: PairYield) -> str:
    return (
        "<tr>"
        f"<td>{escape(pair.baseline_name)}</td>"
        f"<td>{escape(pair.strategy_name)}</td>"
        f"<td>{pair.matches}</td>"
        f"<td>{pair.baseline_hits}</td>"
        f"<td>{pair.strategy_hits}</td>"
        f"<td>{_pct(pair.baseline_yield)}</td>"
        f"<td>{_pct(pair.strategy_yield)}</td>"
        "</tr>"
    )


def render_recommendation_cards(cards: list[dict[str, object]]) -> str:
    """Cards on the board. The operator types the token."""
    if not cards:
        return ""
    blocks = "".join(_recommendation_card(card) for card in cards)
    return f'<section class="reco"><h2>Rekomendacje</h2>{blocks}</section>'


def _recommendation_card(card: dict[str, object]) -> str:
    raw_id = card["id"]
    assert isinstance(raw_id, int)
    coupon_id = raw_id
    legs = card["legs"]
    leg_html = []
    assert isinstance(legs, list)
    for leg in legs:
        assert isinstance(leg, dict)
        raw_fixture = leg["fixture_id"]
        assert isinstance(raw_fixture, int)
        fixture_id = raw_fixture
        leg_html.append(
            "<li>"
            f"Mecz {fixture_id}, {escape(str(leg['score']))}, "
            f"Over {escape(str(leg['line']))} @ {escape(str(leg['odd']))} "
            f"(propozycja {escape(str(leg['proposed']))})"
            f'<label>kurs <input name="odd_{fixture_id}" '
            f'value="{escape(str(leg["odd"]))}"></label>'
            f'<label><input type="checkbox" name="remove_{fixture_id}"> usuń</label>'
            "</li>"
        )
    warning = ""
    if card.get("below"):
        warning = (
            '<p class="warn">Kurs łączny jest poniżej progu strategii. '
            "Potwierdzenie jest możliwe.</p>"
        )
    action = f"/advisor/recommendations/{coupon_id}"
    return (
        "<article>"
        f"<h3>Kupon {coupon_id} · {escape(str(card['status']))}</h3>"
        f"<p>Stawka {escape(str(card['stake']))}, "
        f"kurs {escape(str(card['combined']))}. "
        f"Ważny jeszcze {escape(str(card['remaining']))} s.</p>"
        f"{warning}<ul>{''.join(leg_html)}</ul>"
        f'<form method="post" action="{action}/accept">'
        '<button type="submit">Akceptuj</button></form>'
        f'<form method="post" action="{action}/modify">'
        f'<label>stawka <input name="stake" '
        f'value="{escape(str(card["stake"]))}"></label>'
        f"{''.join(leg_html)}"
        '<button type="submit">Koryguj</button></form>'
        f'<form method="post" action="{action}/place">'
        '<button type="submit">Potwierdź zagranie</button></form>'
        f'<form method="post" action="{action}/reject">'
        '<button type="submit">Odrzuć</button></form>'
        f'<form method="post" action="{action}/not-placed">'
        '<button type="submit">Nie zagrano</button></form>'
        "</article>"
    )


def _money(value: Decimal) -> str:
    shown = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return format(shown, "f").replace(".", ",")


def _odd(value: Decimal | None) -> str:
    if value is None:
        return "—"
    shown = value.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return format(shown, "f").replace(".", ",")


def _pct(rate: Decimal | None) -> str:
    if rate is None:
        return "—"
    shown = (rate * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return format(shown, "f").replace(".", ",") + "%"
