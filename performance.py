"""
performance.py — 성과 지표 계산

CAGR, MDD, 샤프, 칼마, 벤치마크 알파
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

RESULTS_DIR = "results"
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")

# 한글 폰트 설정 (Windows)
_font_candidates = ["Malgun Gothic", "NanumGothic", "AppleGothic"]
_used_font = None
for _f in _font_candidates:
    if any(_f.lower() in fnt.name.lower() for fnt in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        _used_font = _f
        break
plt.rcParams["axes.unicode_minus"] = False


def calc_cagr(returns: pd.Series) -> float:
    """복리 연환산 수익률."""
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    return float((1 + returns).prod() ** (252 / len(returns)) - 1)


def calc_mdd(returns: pd.Series) -> float:
    """MDD: 복리 누적곱 기반."""
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    cumulative = (1 + returns).cumprod()
    return float((cumulative / cumulative.cummax() - 1).min())


def calc_sharpe(returns: pd.Series, risk_free_annual: float = 0.03) -> float:
    """샤프 지수: 무위험수익률(연 3%) 차감."""
    returns = returns.dropna()
    if len(returns) == 0 or returns.std() == 0:
        return np.nan
    rf = (1 + risk_free_annual) ** (1 / 252) - 1
    excess = returns - rf
    return float(excess.mean() / returns.std() * np.sqrt(252))


def calc_calmar(returns: pd.Series) -> float:
    """칼마 비율: CAGR / |MDD|."""
    mdd = abs(calc_mdd(returns))
    cagr = calc_cagr(returns)
    if mdd == 0:
        return np.nan
    return float(cagr / mdd)


def calc_alpha(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """연환산 알파 = 포트폴리오 CAGR - 벤치마크 CAGR."""
    return calc_cagr(portfolio_returns) - calc_cagr(benchmark_returns)


def calc_win_rate(returns: pd.Series) -> float:
    """양수 수익률 비중."""
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    return float((returns > 0).sum() / len(returns))


def summarize(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    label: str = "포트폴리오",
) -> dict:
    """전체 성과 지표 딕셔너리 반환."""
    result = {
        "label": label,
        "CAGR": calc_cagr(portfolio_returns),
        "MDD": calc_mdd(portfolio_returns),
        "Sharpe": calc_sharpe(portfolio_returns),
        "Calmar": calc_calmar(portfolio_returns),
        "Win_Rate": calc_win_rate(portfolio_returns),
        "Total_Return": float((1 + portfolio_returns.dropna()).prod() - 1),
    }
    if benchmark_returns is not None:
        result["Alpha"] = calc_alpha(portfolio_returns, benchmark_returns)
        result["Benchmark_CAGR"] = calc_cagr(benchmark_returns)
    return result


def print_summary(metrics: dict) -> None:
    print(f"\n{'='*45}")
    print(f"  {metrics['label']} 성과 지표")
    print(f"{'='*45}")
    print(f"  CAGR          : {metrics['CAGR']*100:>8.2f}%")
    print(f"  MDD           : {metrics['MDD']*100:>8.2f}%")
    print(f"  샤프 지수     : {metrics['Sharpe']:>8.3f}")
    print(f"  칼마 비율     : {metrics['Calmar']:>8.3f}")
    print(f"  승률          : {metrics['Win_Rate']*100:>8.1f}%")
    print(f"  누적 수익률   : {metrics['Total_Return']*100:>8.2f}%")
    if "Alpha" in metrics:
        print(f"  벤치마크 CAGR : {metrics['Benchmark_CAGR']*100:>8.2f}%")
        print(f"  알파          : {metrics['Alpha']*100:>8.2f}%p")
    print(f"{'='*45}")
    print("  ※ 생존 편향 포함 — 실제 수익률은 보수적으로 해석 필요")


def check_targets(metrics: dict) -> None:
    """성과 목표 달성 여부 체크."""
    targets = {
        "CAGR (vs 코스피+5%p 별도 비교 필요)": (metrics["CAGR"] > 0, f"{metrics['CAGR']*100:.2f}%"),
        "MDD ≤ -40%": (metrics["MDD"] >= -0.40, f"{metrics['MDD']*100:.2f}%"),
        "샤프 ≥ 0.5": (metrics["Sharpe"] >= 0.5, f"{metrics['Sharpe']:.3f}"),
        "칼마 ≥ 0.5": (metrics["Calmar"] >= 0.5, f"{metrics['Calmar']:.3f}"),
    }
    if "Alpha" in metrics:
        targets["알파 ≥ 3%p"] = (metrics["Alpha"] >= 0.03, f"{metrics['Alpha']*100:.2f}%p")

    print("\n  [목표 달성 여부]")
    for name, (ok, val) in targets.items():
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}: {val}")


def plot_results(
    equity_curve: pd.Series,
    benchmark_curve: pd.Series | None = None,
    title: str = "백테스트 결과",
    save_path: str | None = None,
) -> None:
    """누적 수익률 차트 출력 및 저장."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]})

    ax1 = axes[0]
    ax1.plot(equity_curve.index, equity_curve.values, label="포트폴리오", linewidth=1.5, color="steelblue")
    if benchmark_curve is not None:
        ax1.plot(benchmark_curve.index, benchmark_curve.values, label="코스피", linewidth=1.2,
                 color="orange", linestyle="--", alpha=0.8)
    ax1.set_title(title, fontsize=14)
    ax1.set_ylabel("누적 수익률 (배)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 낙폭 차트
    ax2 = axes[1]
    drawdown = equity_curve / equity_curve.cummax() - 1
    ax2.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.4, label="낙폭")
    ax2.set_ylabel("낙폭")
    ax2.set_xlabel("날짜")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"차트 저장: {save_path}")
    else:
        plt.show()

    plt.close()
