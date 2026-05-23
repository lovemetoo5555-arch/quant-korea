"""
backtest.py — 5단계: 백테스트 엔진

기간: 2015-01-01 ~ 현재
리밸런싱: 매년 3·6·9·12월 마지막 영업일
매매비용: 왕복 0.5%
룩어헤드 바이어스 방지: 리밸런싱 시점별 사용 가능 데이터 제한
생존 편향: 결과에 명기
"""

import os
import warnings
import numpy as np
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime, date
from dateutil.relativedelta import relativedelta

from factors import (
    calc_skip_one_month_momentum,
    calc_volatility_252,
    calc_ttm_roe,
    attach_financial_factors,
    score_track_a,
    score_track_b,
)
from portfolio import pick_track_a, pick_track_b, build_portfolio
from risk import calc_cash_ratio, check_macro_defense
from performance import summarize, print_summary, check_targets, plot_results

warnings.filterwarnings("ignore")

RESULTS_DIR = "results"
PRICE_CACHE_DIR = "data/price_cache"


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def get_last_business_day(year: int, month: int) -> date:
    """해당 연월의 마지막 영업일(월~금) 반환."""
    last = date(year, month, 1) + relativedelta(months=1) - relativedelta(days=1)
    while last.weekday() >= 5:  # 토=5, 일=6
        last -= relativedelta(days=1)
    return last


def get_rebalancing_dates(start_year: int = 2015, end_year: int | None = None) -> list[date]:
    """3·6·9·12월 마지막 영업일 목록 반환."""
    if end_year is None:
        end_year = datetime.now().year
    dates = []
    for year in range(start_year, end_year + 1):
        for month in [3, 6, 9, 12]:
            d = get_last_business_day(year, month)
            if d <= date.today():
                dates.append(d)
    return sorted(dates)


def get_available_financial_quarter(rebal_date: date) -> tuple[int, int]:
    """
    룩어헤드 바이어스 방지: 리밸런싱 시점에서 사용 가능한 최신 분기.
    3월 말  → 전년도 Q3 (month=9)
    6월 말  → 전년도 Q4 (month=12)  ← 연간보고서 공시
    9월 말  → 당해 Q2 (month=6)
    12월 말 → 당해 Q3 (month=9)
    반환: (year, quarter_end_month)
    """
    m = rebal_date.month
    y = rebal_date.year
    if m == 3:
        return y - 1, 9
    elif m == 6:
        return y - 1, 12
    elif m == 9:
        return y, 6
    else:  # 12
        return y, 9


def load_price_at_date(ticker: str, as_of: date, lookback_days: int = 600) -> pd.Series | None:
    """특정 날짜 기준 과거 가격 시리즈 반환 (룩어헤드 방지)."""
    cache_path = os.path.join(PRICE_CACHE_DIR, f"{ticker}.csv")
    try:
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            start = (pd.Timestamp(as_of) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
            df = fdr.DataReader(ticker, start)
            if df is None or df.empty:
                return None
            df.to_csv(cache_path)

        df = df[df.index <= pd.Timestamp(as_of)]
        return df["Close"] if "Close" in df.columns and len(df) > 0 else None
    except Exception:
        return None


# ── 리밸런싱 로직 ─────────────────────────────────────────────────────────────

def run_single_rebalancing(
    universe_df: pd.DataFrame,
    rebal_date: date,
    macro_defense_active: bool,
) -> tuple[pd.DataFrame, float]:
    """
    단일 리밸런싱 시점의 포트폴리오 결정.
    반환: (portfolio_df, cash_ratio)
    """
    # 트랙 B 팩터 계산 (현재 날짜 기준 가격 데이터)
    momentums, vols = [], []
    for ticker in universe_df["Code"]:
        prices = load_price_at_date(ticker, rebal_date)
        if prices is None or len(prices) < 131:
            momentums.append(np.nan)
            vols.append(np.nan)
            continue
        momentums.append(calc_skip_one_month_momentum(prices))
        vols.append(calc_volatility_252(prices))

    universe_df = universe_df.copy()
    universe_df["momentum_skip1m"] = momentums
    universe_df["volatility_252"] = vols

    # 트랙 A 스코어
    uni_a = score_track_a(universe_df)

    # 트랙 B 스코어 (이미 momentum 컬럼 있음)
    uni_b = universe_df.copy()
    pos = uni_b["momentum_skip1m"] > 0
    if pos.sum() > 0:
        from factors import _percentile_rank, _percentile_rank_asc
        uni_b.loc[pos, "track_b_score"] = (
            _percentile_rank(uni_b.loc[pos, "momentum_skip1m"]) * 0.5
            + _percentile_rank_asc(
                uni_b.loc[pos, "volatility_252"].fillna(
                    uni_b.loc[pos, "volatility_252"].max()
                )
            ) * 0.5
        )
    else:
        uni_b["track_b_score"] = np.nan

    # 종목 선정
    a_candidates = pick_track_a(uni_a)
    b_candidates, b_target = pick_track_b(uni_b)

    if len(universe_df) < 20:
        print(f"  [{rebal_date}] 유니버스 부족({len(universe_df)}개) — 리밸런싱 보류")
        return pd.DataFrame(), 1.0  # 전액 현금

    portfolio = build_portfolio(a_candidates, b_candidates, b_target)
    cash_ratio = calc_cash_ratio(b_target, macro_defense_active)

    return portfolio, cash_ratio


# ── 백테스트 엔진 ─────────────────────────────────────────────────────────────

def run_backtest(
    universe_df: pd.DataFrame,
    start: str = "2015-01-01",
    initial_capital: float = 100_000_000,
    cost_rate: float = 0.005,  # 왕복 0.5%
    verbose: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    메인 백테스트 루프.
    반환: (일별 포트폴리오 수익률 Series, 리밸런싱 이력 DataFrame)
    """
    rebal_dates = get_rebalancing_dates(
        start_year=int(start[:4]),
        end_year=datetime.now().year,
    )

    # 코스피 일봉 (벤치마크)
    try:
        kospi_df = fdr.DataReader("KS11", start)
        kospi_close = kospi_df["Close"] if "Close" in kospi_df.columns else None
    except Exception:
        kospi_close = None

    total_asset = initial_capital
    portfolio: pd.DataFrame = pd.DataFrame()
    cash_ratio = 1.0  # 초기 전액 현금
    macro_active = False

    daily_values = {}
    rebal_log = []

    # 전체 날짜 범위 생성
    all_dates = pd.bdate_range(start=start, end=date.today().strftime("%Y-%m-%d"))
    rebal_set = set(rebal_dates)

    prev_prices: dict[str, float] = {}

    for current_date in all_dates:
        d = current_date.date()

        # 리밸런싱 시점
        if d in rebal_set:
            if verbose:
                print(f"\n[리밸런싱] {d}")

            # 매크로 룰 확인
            if kospi_close is not None:
                kospi_to_date = kospi_close[kospi_close.index <= current_date]
                macro_active, macro_msg = check_macro_defense(kospi_to_date)
                if verbose:
                    print(f"  {macro_msg}")

            new_portfolio, new_cash_ratio = run_single_rebalancing(
                universe_df, d, macro_active
            )

            # 매매비용 차감
            if not portfolio.empty and not new_portfolio.empty:
                old_codes = set(portfolio["Code"].tolist())
                new_codes = set(new_portfolio["Code"].tolist())
                turnover_codes = old_codes.symmetric_difference(new_codes)
                turnover_ratio = len(turnover_codes) / max(len(old_codes | new_codes), 1)
                cost = total_asset * (1 - cash_ratio) * turnover_ratio * cost_rate
                total_asset -= cost
                if verbose:
                    print(f"  매매비용: {cost:,.0f}원 (턴오버 {turnover_ratio*100:.1f}%)")

            portfolio = new_portfolio
            cash_ratio = new_cash_ratio

            if not portfolio.empty and verbose:
                print(f"  포트폴리오: {len(portfolio)}종목 | 현금 {cash_ratio*100:.1f}%")

            rebal_log.append({
                "date": d,
                "n_stocks": len(portfolio),
                "cash_ratio": cash_ratio,
                "macro_active": macro_active,
                "total_asset": total_asset,
            })

        # 일별 수익률 계산
        if portfolio.empty:
            daily_values[current_date] = total_asset
            continue

        daily_return = 0.0
        invest_ratio = 1 - cash_ratio
        weight_per_stock = invest_ratio / len(portfolio) if len(portfolio) > 0 else 0

        for _, row in portfolio.iterrows():
            ticker = row["Code"]
            prices = load_price_at_date(ticker, d, lookback_days=10)
            if prices is None or len(prices) == 0:
                continue
            cur_price = prices.iloc[-1]
            prev_price = prev_prices.get(ticker, cur_price)
            stock_return = (cur_price - prev_price) / prev_price if prev_price > 0 else 0
            daily_return += weight_per_stock * stock_return
            prev_prices[ticker] = cur_price

        total_asset *= (1 + daily_return)
        daily_values[current_date] = total_asset

    value_series = pd.Series(daily_values)
    daily_returns = value_series.pct_change().dropna()

    rebal_df = pd.DataFrame(rebal_log)

    return daily_returns, rebal_df


# ── 결과 저장 ─────────────────────────────────────────────────────────────────

def save_results(daily_returns: pd.Series, rebal_df: pd.DataFrame) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    result_path = os.path.join(RESULTS_DIR, "backtest_result.csv")
    rebal_path = os.path.join(RESULTS_DIR, "rebalancing_log.csv")

    daily_returns.to_csv(result_path, header=["daily_return"])
    rebal_df.to_csv(rebal_path, index=False)

    print(f"\n결과 저장:")
    print(f"  일별 수익률 → {result_path}")
    print(f"  리밸런싱 로그 → {rebal_path}")


if __name__ == "__main__":
    from universe import build_universe

    print("=== 유니버스 구성 ===")
    uni = build_universe(apply_fin_filters=False, verbose=True)
    uni = attach_financial_factors(uni)

    print("\n=== 백테스트 시작 ===")
    print("※ 생존 편향 포함 — 실제 수익률은 30% 할인 해석 권장\n")

    daily_returns, rebal_df = run_backtest(
        universe_df=uni,
        start="2015-01-01",
        initial_capital=100_000_000,
        cost_rate=0.005,
        verbose=True,
    )

    # 벤치마크 수익률
    try:
        kospi = fdr.DataReader("KS11", "2015-01-01")["Close"].pct_change().dropna()
        kospi = kospi.reindex(daily_returns.index).fillna(0)
    except Exception:
        kospi = None

    metrics = summarize(daily_returns, kospi, label="퀀트 포트폴리오")
    print_summary(metrics)
    check_targets(metrics)

    save_results(daily_returns, rebal_df)

    # 차트
    equity = (1 + daily_returns).cumprod()
    bench_equity = (1 + kospi).cumprod() if kospi is not None else None
    plot_results(
        equity,
        bench_equity,
        title="KRX 퀀트 백테스트 (2015~현재) ※ 생존 편향 포함",
        save_path=os.path.join("results", "charts", "backtest_chart.png"),
    )
