"""
main.py — 전체 실행 진입점

사용법:
  python main.py                    # 백테스트 전체 실행
  python main.py --mode universe    # 유니버스 확인만
  python main.py --mode portfolio   # 현재 포트폴리오 확인
  python main.py --mode backtest    # 백테스트
  python main.py --start 2018-01-01 # 시작 날짜 지정
"""

import argparse
import sys
import os
import pandas as pd
import FinanceDataReader as fdr

from universe import build_universe
from factors import attach_financial_factors, score_track_a, score_track_b
from portfolio import pick_track_a, pick_track_b, build_portfolio, portfolio_summary
from risk import calc_cash_ratio, check_macro_defense
from performance import summarize, print_summary, check_targets, plot_results


def mode_universe(args):
    """유니버스 필터링 결과 출력."""
    print("\n" + "="*50)
    print("  1단계: 유니버스 필터링")
    print("="*50)
    uni = build_universe(apply_fin_filters=args.fin_filters, verbose=True)
    print(f"\n최종 유니버스: {len(uni)}개 종목")
    print(uni[["Code", "Name", "Marcap", "WI26"]].to_string(index=False))
    return uni


def mode_portfolio(args):
    """현재 포트폴리오 구성 출력."""
    print("\n" + "="*50)
    print("  현재 포트폴리오 구성")
    print("="*50)

    uni = build_universe(apply_fin_filters=args.fin_filters, verbose=True)
    uni = attach_financial_factors(uni)

    # 팩터 스코어링
    print("\n트랙 A 스코어링...")
    uni_a = score_track_a(uni)

    print("트랙 B 스코어링 (가격 데이터 수집 중)...")
    uni_b = score_track_b(uni)

    # 매크로 룰
    try:
        kospi = fdr.DataReader("KS11", "2023-01-01")["Close"]
        macro_active, macro_msg = check_macro_defense(kospi)
    except Exception:
        macro_active, macro_msg = False, "코스피 데이터 조회 실패"
    print(f"\n매크로 룰: {macro_msg}")

    # 포트폴리오 구성
    a_candidates = pick_track_a(uni_a)
    b_candidates, b_target = pick_track_b(uni_b)
    portfolio = build_portfolio(a_candidates, b_candidates, b_target)
    cash_ratio = calc_cash_ratio(b_target, macro_active)

    portfolio_summary(portfolio, cash_ratio)

    # CSV 저장
    os.makedirs("results", exist_ok=True)
    portfolio.to_csv("results/current_portfolio.csv", index=False, encoding="utf-8-sig")
    print("\n포트폴리오 저장: results/current_portfolio.csv")

    return portfolio, cash_ratio


def mode_backtest(args):
    """백테스트 실행."""
    from backtest import run_backtest, save_results

    print("\n" + "="*50)
    print("  백테스트 엔진 실행")
    print(f"  기간: {args.start} ~ 현재")
    print(f"  초기 자본: {args.capital:,.0f}원")
    print(f"  매매비용: {args.cost*100:.2f}%")
    print("  ※ 생존 편향 포함 — 실제 수익률 30% 할인 권장")
    print("="*50)

    uni = build_universe(apply_fin_filters=False, verbose=False)
    uni = attach_financial_factors(uni)

    daily_returns, rebal_df = run_backtest(
        universe_df=uni,
        start=args.start,
        initial_capital=args.capital,
        cost_rate=args.cost,
        verbose=args.verbose,
    )

    if daily_returns.empty:
        print("백테스트 결과 없음.")
        return

    # 벤치마크 (코스피)
    try:
        kospi_raw = fdr.DataReader("KS11", args.start)["Close"]
        kospi_ret = kospi_raw.pct_change().dropna()
        kospi_ret = kospi_ret.reindex(daily_returns.index).fillna(0)
    except Exception:
        kospi_ret = None
        print("코스피 벤치마크 로드 실패 — 알파 계산 생략")

    # 성과 지표
    metrics = summarize(daily_returns, kospi_ret, label="퀀트 포트폴리오")
    print_summary(metrics)
    check_targets(metrics)

    # 저장
    save_results(daily_returns, rebal_df)

    # 차트
    equity = (1 + daily_returns).cumprod()
    bench_equity = (1 + kospi_ret).cumprod() if kospi_ret is not None else None
    plot_results(
        equity,
        bench_equity,
        title=f"KRX 퀀트 백테스트 ({args.start}~현재) ※ 생존 편향 포함",
        save_path=os.path.join("results", "charts", "backtest_chart.png"),
    )

    return daily_returns, metrics


def main():
    parser = argparse.ArgumentParser(description="KRX 퀀트 투자 시스템")
    parser.add_argument(
        "--mode",
        choices=["universe", "portfolio", "backtest"],
        default="backtest",
        help="실행 모드 (기본: backtest)",
    )
    parser.add_argument("--start", default="2015-01-01", help="백테스트 시작일")
    parser.add_argument("--capital", type=float, default=100_000_000, help="초기 자본금")
    parser.add_argument("--cost", type=float, default=0.005, help="왕복 매매비용 비율")
    parser.add_argument("--fin-filters", action="store_true", help="재무 필터(5·6) 적용")
    parser.add_argument("--verbose", action="store_true", default=True, help="상세 로그 출력")

    args = parser.parse_args()

    # 디렉토리 보장
    for d in ["data/price_cache", "data/financial_cache", "results/charts"]:
        os.makedirs(d, exist_ok=True)

    if args.mode == "universe":
        mode_universe(args)
    elif args.mode == "portfolio":
        mode_portfolio(args)
    else:
        mode_backtest(args)


if __name__ == "__main__":
    main()
