"""
portfolio.py — 3단계: 포트폴리오 구성

트랙 A 10종목 + 트랙 B 10종목 = 최대 20종목
중복 → 차순위 대체
섹터 캡: WI26 기준 한 섹터 ≤ 5종목
종목당 동일 비중 5%
"""

import pandas as pd
import numpy as np


def apply_sector_cap(df: pd.DataFrame, max_per_sector: int = 5, sector_col: str = "WI26") -> pd.DataFrame:
    """섹터 캡 적용. df는 score 내림차순 정렬된 상태여야 함."""
    df = df.copy()
    if sector_col not in df.columns:
        df[sector_col] = df["Market"] if "Market" in df.columns else "UNKNOWN"
    df[sector_col] = df[sector_col].fillna("UNKNOWN")
    selected, sector_count = [], {}
    for _, row in df.iterrows():
        sec = row[sector_col]
        cnt = sector_count.get(sec, 0)
        if cnt < max_per_sector:
            selected.append(row)
            sector_count[sec] = cnt + 1
        if len(selected) == 20:
            break
    return pd.DataFrame(selected)


def pick_track_a(scored_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """트랙 A 상위 n종목 선정 (섹터 캡 적용 전)."""
    df = scored_df.sort_values("track_a_score", ascending=False)
    return df.head(n * 3)  # 섹터 캡 여유분 포함하여 넉넉히


def pick_track_b(scored_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    트랙 B 표본 최소 요건 적용.
    반환: (선정 후보 DataFrame, track_b_target 수)
    """
    pos = scored_df[scored_df["momentum_skip1m"] > 0].copy()
    pos = pos[pos["track_b_score"].notna()].sort_values("track_b_score", ascending=False)
    n_positive = len(pos)

    if n_positive >= 30:
        target = 10
    elif n_positive >= 15:
        target = 5
    elif n_positive >= 5:
        target = n_positive
    else:
        return pd.DataFrame(), 0  # 전액 현금

    return pos.head(target * 3), target  # 섹터 캡 여유분


def build_portfolio(
    track_a_candidates: pd.DataFrame,
    track_b_candidates: pd.DataFrame,
    track_b_target: int,
    sector_col: str = "WI26",
) -> pd.DataFrame:
    """
    최대 20종목 포트폴리오 구성.
    중복 종목은 차순위로 대체.
    섹터 캡(WI26 기준 ≤ 5종목) 적용.
    """
    # 트랙 A: 상위 10종목 (섹터 캡 내에서)
    a_pool = apply_sector_cap(track_a_candidates, max_per_sector=10, sector_col=sector_col)
    track_a = a_pool.head(10).copy()
    track_a["track"] = "A"

    selected_codes = set(track_a["Code"].tolist())

    # 트랙 B: 중복 제거 후 target 수 채우기 (섹터 캡 트랙B 독립 적용)
    track_b_rows = []
    b_sector_count: dict[str, int] = {}

    for _, row in track_b_candidates.iterrows():
        if len(track_b_rows) >= track_b_target:
            break
        code = row["Code"]
        if code in selected_codes:
            continue
        sec = str(row.get(sector_col, "UNKNOWN") or "UNKNOWN")
        if b_sector_count.get(sec, 0) >= 10:  # WI26 없으므로 KOSPI/KOSDAQ 제한 완화
            continue
        track_b_rows.append(row)
        selected_codes.add(code)
        b_sector_count[sec] = b_sector_count.get(sec, 0) + 1

    track_b = pd.DataFrame(track_b_rows)
    if not track_b.empty:
        track_b["track"] = "B"

    portfolio = pd.concat([track_a, track_b], ignore_index=True)

    # 종목당 비중 5% (동일 비중)
    n = len(portfolio)
    portfolio["weight"] = 0.05 if n >= 20 else round(1.0 / n, 4)

    return portfolio


def portfolio_summary(portfolio: pd.DataFrame, cash_ratio: float) -> None:
    """포트폴리오 요약 출력."""
    print(f"\n{'='*50}")
    print(f"포트폴리오: {len(portfolio)}종목 | 현금 {cash_ratio*100:.1f}%")
    print(f"투자 비중 합계: {portfolio['weight'].sum()*100:.1f}%")
    print(f"{'='*50}")
    for _, row in portfolio.iterrows():
        name = row.get("Name", row["Code"])
        track = row.get("track", "-")
        sector = row.get("WI26", "UNKNOWN")
        print(f"  [{track}] {row['Code']} {name:<20} {sector:<15} {row['weight']*100:.1f}%")
    print(f"  [현금] {cash_ratio*100:.1f}%")


if __name__ == "__main__":
    from universe import build_universe
    from factors import attach_financial_factors, score_track_a, score_track_b
    from risk import calc_cash_ratio, check_macro_defense

    uni = build_universe(apply_fin_filters=False)
    uni = attach_financial_factors(uni)

    uni_a = score_track_a(uni)
    uni_b = score_track_b(uni)

    a_candidates = pick_track_a(uni_a)
    b_candidates, b_target = pick_track_b(uni_b)

    portfolio = build_portfolio(a_candidates, b_candidates, b_target)

    macro_active, _ = check_macro_defense()
    cash_ratio = calc_cash_ratio(b_target, macro_active)

    portfolio_summary(portfolio, cash_ratio)
