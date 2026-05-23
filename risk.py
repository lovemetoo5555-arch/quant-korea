"""
risk.py — 4단계: 위험 관리

매크로 방어 룰: 코스피 60일 MA 기준 3영업일 연속 확인
현금 비중: Max(트랙B 자동현금, 매크로룰 현금) 방식
비상 편출 조건 체크
"""

import numpy as np
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime, timedelta


KOSPI_CODE = "KS11"
MA_WINDOW = 60
MACRO_CONSECUTIVE = 3
MACRO_CASH_RATIO = 0.30
MACRO_WEIGHT_REDUCED = 0.035  # 발동 시 종목당 비중 3.5%


def get_kospi_series(days_back: int = 200) -> pd.Series:
    """코스피 종가 시리즈 반환."""
    start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    try:
        df = fdr.DataReader(KOSPI_CODE, start)
        return df["Close"] if "Close" in df.columns else pd.Series(dtype=float)
    except Exception:
        return pd.Series(dtype=float)


def check_macro_defense(
    prices: pd.Series | None = None,
    n_consecutive: int = MACRO_CONSECUTIVE,
    ma_window: int = MA_WINDOW,
) -> tuple[bool, str]:
    """
    코스피 60일 MA 기반 매크로 방어 룰.
    반환: (발동 여부, 상태 메시지)

    발동: 종가가 60일 MA 아래로 n일 연속
    해제: 종가가 60일 MA 위로 n일 연속
    초기 상태는 비발동.
    """
    if prices is None:
        prices = get_kospi_series()

    if prices.empty or len(prices) < ma_window + n_consecutive:
        return False, "데이터 부족 — 매크로룰 비활성"

    ma = prices.rolling(ma_window).mean()
    recent = prices.iloc[-(n_consecutive + 5):]
    recent_ma = ma.iloc[-(n_consecutive + 5):]

    below = (recent < recent_ma).iloc[-n_consecutive:]
    above = (recent > recent_ma).iloc[-n_consecutive:]

    if below.all():
        return True, f"매크로 방어 발동 (코스피 {n_consecutive}일 연속 60MA 하회)"
    if above.all():
        return False, f"매크로 방어 해제 (코스피 {n_consecutive}일 연속 60MA 상회)"

    # 중간 상태: 이전 상태 유지 → 기본 비발동으로 보수적 처리
    return False, "매크로룰 판단 불명확 — 비발동 유지"


def calc_cash_ratio(
    track_b_stocks: int,
    macro_defense_active: bool,
    macro_cash_ratio: float = MACRO_CASH_RATIO,
) -> float:
    """
    현금 비중: Max(트랙B 자동현금, 매크로룰 현금)
    절대 합산하지 않음.
    """
    total_stocks = 10 + track_b_stocks
    track_b_cash = 1.0 - (total_stocks * 0.05)
    track_b_cash = max(0.0, track_b_cash)  # 음수 방지
    macro_cash = macro_cash_ratio if macro_defense_active else 0.0
    return max(track_b_cash, macro_cash)


def get_weight_per_stock(macro_defense_active: bool) -> float:
    """종목당 비중. 매크로 발동 시 3.5%, 평상시 5%."""
    return MACRO_WEIGHT_REDUCED if macro_defense_active else 0.05


# ── 비상 편출 조건 ────────────────────────────────────────────────────────────

EMERGENCY_KEYWORDS = ["관리종목", "투자유의", "상장폐지", "횡령", "배임"]


def check_emergency_exit(ticker: str, news_text: str = "") -> bool:
    """
    비상 편출 조건 체크.
    실전에서는 공시 API(KIND, OpenDartReader)와 연동 필요.
    현재는 news_text 키워드 매칭으로 단순 구현.
    """
    for keyword in EMERGENCY_KEYWORDS:
        if keyword in news_text:
            return True
    return False


# ── 리밸런싱 총괄 ─────────────────────────────────────────────────────────────

def execute_rebalancing(
    current_portfolio: pd.DataFrame,
    universe_df: pd.DataFrame,
    macro_defense_active: bool,
    total_asset: float,
) -> float | None:
    """
    리밸런싱 총괄 함수.
    반환: 종목당 배분 금액 (None이면 리밸런싱 보류).
    """
    if len(universe_df) < 20:
        print(f"유니버스 {len(universe_df)}개 < 20개. 리밸런싱 보류.")
        return None

    track_b_candidates = universe_df[universe_df.get("momentum_skip1m", pd.Series()) > 0] \
        if "momentum_skip1m" in universe_df.columns else pd.DataFrame()
    n_positive = len(track_b_candidates)

    if n_positive >= 30:
        track_b_target = 10
    elif n_positive >= 15:
        track_b_target = 5
    elif n_positive >= 5:
        track_b_target = n_positive
    else:
        track_b_target = 0

    cash_ratio = calc_cash_ratio(track_b_target, macro_defense_active)
    invest_amount = total_asset * (1 - cash_ratio)
    target_stock_count = 10 + track_b_target

    if target_stock_count == 0:
        return 0.0

    amount_per_stock = invest_amount / target_stock_count
    return amount_per_stock


if __name__ == "__main__":
    kospi = get_kospi_series()
    active, msg = check_macro_defense(kospi)
    print(f"매크로 방어: {msg}")

    for b_stocks in [10, 5, 0]:
        for macro in [False, True]:
            cash = calc_cash_ratio(b_stocks, macro)
            print(f"  트랙B={b_stocks}종목, 매크로={'발동' if macro else '해제'} → 현금 {cash*100:.1f}%")
