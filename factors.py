"""
factors.py — 2단계: 팩터 스코어링

트랙 A (가치+퀄리티): PER 25% / PBR 25% / TTM ROE 25% / 영업이익률 25%
트랙 B (모멘텀+안정성): 스킵-원먼스 모멘텀 50% / 52주 변동성 50%
"""

import os
import numpy as np
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime, timedelta

PRICE_CACHE_DIR = "data/price_cache"


# ── 가격 데이터 ───────────────────────────────────────────────────────────────

def _load_price(ticker: str, start: str = "2019-01-01") -> pd.Series | None:
    cache_path = os.path.join(PRICE_CACHE_DIR, f"{ticker}.csv")
    if os.path.exists(cache_path):
        mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
        df_check = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if (datetime.now() - mtime).days < 1 and len(df_check) >= 131:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return df["Close"] if "Close" in df.columns else None
    try:
        df = fdr.DataReader(ticker, start)
        if df is None or df.empty:
            return None
        df.to_csv(cache_path)
        return df["Close"] if "Close" in df.columns else None
    except Exception:
        return None


# ── 핵심 계산 함수 ────────────────────────────────────────────────────────────

def calc_ttm_roe(net_income_ttm: float, current_quarter_equity: float) -> float:
    """TTM ROE: 분모 = 최근 분기말 자기자본 단일값"""
    if current_quarter_equity <= 0:
        return np.nan
    return (net_income_ttm / current_quarter_equity) * 100


def calc_skip_one_month_momentum(prices: pd.Series) -> float:
    """스킵-원먼스 모멘텀: prices[-130] 대비 prices[-21] 수익률"""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices의 index는 DatetimeIndex여야 합니다.")
    prices = prices.dropna()
    if len(prices) < 131:
        return np.nan
    return float(prices.iloc[-21] / prices.iloc[-130] - 1)


def calc_volatility_252(prices: pd.Series) -> float:
    """52주(250 영업일) 연율화 변동성"""
    prices = prices.dropna()
    if len(prices) < 30:
        return np.nan
    n = min(250, len(prices))
    rets = prices.iloc[-n:].pct_change().dropna()
    return float(rets.std() * np.sqrt(252))


def _percentile_rank(series: pd.Series) -> pd.Series:
    """백분위 rank: (1 - 순위/전체) × 100, 높을수록 좋음"""
    rank = series.rank(ascending=True, method="average")
    return (1 - rank / len(series)) * 100


def _percentile_rank_asc(series: pd.Series) -> pd.Series:
    """낮을수록 좋은 팩터용 (PER, PBR, 변동성)"""
    rank = series.rank(ascending=False, method="average")
    return (1 - rank / len(series)) * 100


# ── 트랙 A: 가치 + 퀄리티 ─────────────────────────────────────────────────────

def score_track_a(universe_df: pd.DataFrame) -> pd.DataFrame:
    """
    universe_df 필수 컬럼: Code, Name, PER, PBR, TTM_ROE, OP_MARGIN
    PER 음수 → EV_EBITDA 컬럼(있으면) 대체, 둘 다 음수 → 0점
    반환: 원본 + track_a_score 컬럼
    """
    df = universe_df.copy()

    # PER 점수
    def per_score(row):
        per = row.get("PER", np.nan)
        if pd.isna(per) or per <= 0:
            ev = row.get("EV_EBITDA", np.nan)
            if pd.notna(ev) and ev > 0:
                return ev  # 대체값, 나중에 rank
            return np.nan
        return per

    df["_per_val"] = df.apply(per_score, axis=1)

    # 백분위 rank (낮을수록 고득점)
    valid_per = df["_per_val"].notna()
    df.loc[valid_per, "score_per"] = _percentile_rank_asc(df.loc[valid_per, "_per_val"])
    df["score_per"] = df["score_per"].fillna(0)

    valid_pbr = df["PBR"].notna() & (df["PBR"] > 0)
    df.loc[valid_pbr, "score_pbr"] = _percentile_rank_asc(df.loc[valid_pbr, "PBR"])
    df["score_pbr"] = df["score_pbr"].fillna(0)

    valid_roe = df["TTM_ROE"].notna()
    df.loc[valid_roe, "score_roe"] = _percentile_rank(df.loc[valid_roe, "TTM_ROE"])
    df["score_roe"] = df["score_roe"].fillna(0)

    valid_op = df["OP_MARGIN"].notna()
    df.loc[valid_op, "score_op"] = _percentile_rank(df.loc[valid_op, "OP_MARGIN"])
    df["score_op"] = df["score_op"].fillna(0)

    df["track_a_score"] = (
        df["score_per"] * 0.25
        + df["score_pbr"] * 0.25
        + df["score_roe"] * 0.25
        + df["score_op"] * 0.25
    )

    drop_cols = [c for c in ["_per_val", "score_per", "score_pbr", "score_roe", "score_op"] if c in df.columns]
    return df.drop(columns=drop_cols).sort_values("track_a_score", ascending=False)


# ── 트랙 B: 모멘텀 + 안정성 ──────────────────────────────────────────────────

def score_track_b(universe_df: pd.DataFrame, price_start: str = "2019-01-01") -> pd.DataFrame:
    """
    모멘텀·변동성 계산 후 track_b_score 부여.
    양수 모멘텀 종목만 스코어 부여 (음수 → track_b_score = NaN).
    """
    df = universe_df.copy()
    momentums, vols = [], []

    for ticker in df["Code"]:
        prices = _load_price(ticker, start=price_start)
        if prices is None:
            momentums.append(np.nan)
            vols.append(np.nan)
            continue
        momentums.append(calc_skip_one_month_momentum(prices))
        vols.append(calc_volatility_252(prices))

    df["momentum_skip1m"] = momentums
    df["volatility_252"] = vols

    # 양수 모멘텀 종목만
    pos = df["momentum_skip1m"] > 0
    df.loc[pos, "score_mom"] = _percentile_rank(df.loc[pos, "momentum_skip1m"])
    df.loc[pos, "score_vol"] = _percentile_rank_asc(df.loc[pos, "volatility_252"].fillna(df.loc[pos, "volatility_252"].max()))

    df["track_b_score"] = np.nan
    df.loc[pos, "track_b_score"] = (
        df.loc[pos, "score_mom"] * 0.50
        + df.loc[pos, "score_vol"] * 0.50
    )

    drop_cols = [c for c in ["score_mom", "score_vol"] if c in df.columns]
    return df.drop(columns=drop_cols).sort_values("track_b_score", ascending=False, na_position="last")


# ── 팩터 데이터 일괄 수집 ─────────────────────────────────────────────────────

def load_per_pbr(filepath: str = "data/data_3203_20260524.csv") -> pd.DataFrame:
    """KRX에서 다운받은 PER/PBR CSV 로드."""
    import glob, os
    # 최신 파일 자동 선택
    files = sorted(glob.glob("data/data_3203_*.csv"))
    if not files:
        return pd.DataFrame()
    filepath = files[-1]
    df = pd.read_csv(filepath, encoding="cp949")
    df["종목코드"] = df["종목코드"].astype(str).str.zfill(6)
    df = df[["종목코드", "PER", "PBR"]].copy()
    df.columns = ["Code", "PER", "PBR"]
    df.loc[df["PER"] <= 0, "PER"] = np.nan
    df.loc[df["PBR"] <= 0, "PBR"] = np.nan
    return df.set_index("Code")


def attach_financial_factors(universe_df: pd.DataFrame) -> pd.DataFrame:
    """
    universe_df에 PER, PBR, TTM_ROE, OP_MARGIN 컬럼 추가.
    KRX CSV 파일에서 PER/PBR 로드.
    """
    df = universe_df.copy()

    # KRX CSV에서 PER/PBR 로드
    per_pbr = load_per_pbr()
    if not per_pbr.empty:
        df = df.set_index("Code")
        df["PER"] = per_pbr["PER"]
        df["PBR"] = per_pbr["PBR"]
        df = df.reset_index()
    else:
        if "PER" not in df.columns:
            df["PER"] = np.nan
        if "PBR" not in df.columns:
            df["PBR"] = np.nan

    # TTM_ROE, OP_MARGIN은 추후 추가 (현재 NaN)
    if "TTM_ROE" not in df.columns:
        df["TTM_ROE"] = np.nan
    if "OP_MARGIN" not in df.columns:
        df["OP_MARGIN"] = np.nan
    if "EV_EBITDA" not in df.columns:
        df["EV_EBITDA"] = np.nan

    return df


if __name__ == "__main__":
    from universe import build_universe
    uni = build_universe(apply_fin_filters=False, verbose=True)
    uni = attach_financial_factors(uni)
    uni_a = score_track_a(uni)
    print("=== 트랙 A 상위 10종목 ===")
    print(uni_a[["Code", "Name", "PER", "PBR", "track_a_score"]].head(10))

    print("\n=== 트랙 B 스코어링 중... ===")
    uni_b = score_track_b(uni)
    pos_count = (uni_b["momentum_skip1m"] > 0).sum()
    print(f"양수 모멘텀 종목: {pos_count}개")
    print(uni_b[["Code", "Name", "momentum_skip1m", "volatility_252", "track_b_score"]].head(10))
