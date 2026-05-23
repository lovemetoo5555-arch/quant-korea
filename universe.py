"""
universe.py — 1단계: 유니버스 필터링
필터1: 시가총액 ≥ 500억
필터2: 우선주 제거
필터3: 스팩 제거
필터4: 금융업 제거
필터5: 당기순이익 최근 2년 연속 흑자
필터6: 부채비율 ≤ 200% AND 자기자본 > 0
필터7: 이상 거래량 제거 (5일평균/60일평균 ≥ 3.0)
"""

import os
import time
import pandas as pd
import numpy as np
import FinanceDataReader as fdr
from datetime import datetime, timedelta
from pykrx import stock as krx

PRICE_CACHE_DIR = "data/price_cache"
FIN_CACHE_DIR = "data/financial_cache"


# ── 재무 데이터 수집 ──────────────────────────────────────────────────────────

def get_financial_data(ticker: str, refresh: bool = False) -> pd.DataFrame | None:
    """
    FinanceDataReader로 재무제표 수집. 실패 시 None 반환.
    캐시: data/financial_cache/<ticker>.csv
    """
    cache_path = os.path.join(FIN_CACHE_DIR, f"{ticker}.csv")
    if not refresh and os.path.exists(cache_path):
        mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
        if (datetime.now() - mtime).days < 7:
            return pd.read_csv(cache_path, index_col=0)

    try:
        df = fdr.DataReader(ticker, "krx-financial")
        if df is None or df.empty:
            return None
        df.to_csv(cache_path)
        return df
    except Exception:
        return None


def get_price_series(ticker: str, start: str = "2022-01-01", refresh: bool = False) -> pd.Series | None:
    """
    일봉 종가 시리즈 반환. 캐시: data/price_cache/<ticker>.csv
    """
    cache_path = os.path.join(PRICE_CACHE_DIR, f"{ticker}.csv")
    if not refresh and os.path.exists(cache_path):
        mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
        if (datetime.now() - mtime).days < 1:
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


def get_volume_series(ticker: str, start: str = "2022-01-01", refresh: bool = False) -> pd.Series | None:
    """거래량 시리즈 반환 (get_price_series와 같은 캐시 활용)"""
    cache_path = os.path.join(PRICE_CACHE_DIR, f"{ticker}.csv")
    if not refresh and os.path.exists(cache_path):
        mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
        if (datetime.now() - mtime).days < 1:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return df["Volume"] if "Volume" in df.columns else None

    try:
        df = fdr.DataReader(ticker, start)
        if df is None or df.empty:
            return None
        df.to_csv(cache_path)
        return df["Volume"] if "Volume" in df.columns else None
    except Exception:
        return None


# ── 개별 필터 함수 ────────────────────────────────────────────────────────────

def filter_profit(tickers: list[str], as_of_year: int | None = None) -> set[str]:
    """
    필터5: 당기순이익 최근 2년 연속 흑자
    as_of_year: 룩어헤드 바이어스 방지용 기준 연도 (None이면 현재)
    """
    if as_of_year is None:
        as_of_year = datetime.now().year

    passed = set()
    for ticker in tickers:
        fin = get_financial_data(ticker)
        if fin is None:
            continue
        # 연간 당기순이익 컬럼 탐색 (fdr 컬럼명 변동 대응)
        ni_col = None
        for col in fin.columns:
            if "순이익" in col or "NetIncome" in col.lower() or "net_income" in col.lower():
                ni_col = col
                break
        if ni_col is None:
            continue

        fin.index = pd.to_datetime(fin.index, errors="coerce")
        annual = fin[fin.index.year < as_of_year].copy()
        annual = annual.sort_index()
        if len(annual) < 2:
            continue
        recent_two = annual.tail(2)[ni_col]
        if (recent_two > 0).all():
            passed.add(ticker)

    return passed


def filter_debt_ratio(tickers: list[str]) -> set[str]:
    """
    필터6: 부채비율 ≤ 200% AND 자기자본 > 0
    """
    passed = set()
    for ticker in tickers:
        fin = get_financial_data(ticker)
        if fin is None:
            continue

        # 컬럼명 탐색
        debt_col = equity_col = None
        for col in fin.columns:
            cl = col.lower()
            if "부채비율" in col or "debt_ratio" in cl:
                debt_col = col
            if "자기자본" in col or "equity" in cl:
                equity_col = col

        fin.index = pd.to_datetime(fin.index, errors="coerce")
        fin = fin.sort_index()
        latest = fin.iloc[-1] if len(fin) > 0 else None
        if latest is None:
            continue

        if debt_col and equity_col:
            debt_ratio = latest[debt_col]
            equity = latest[equity_col]
        elif equity_col:
            # 부채비율 컬럼 없으면 직접 계산
            asset_col = next((c for c in fin.columns if "자산" in c or "asset" in c.lower()), None)
            if asset_col is None:
                continue
            total_asset = latest[asset_col]
            equity = latest[equity_col]
            total_debt = total_asset - equity
            debt_ratio = (total_debt / equity * 100) if equity > 0 else np.inf
        else:
            continue

        if equity > 0 and debt_ratio <= 200:
            passed.add(ticker)

    return passed


def filter_volume_spike(tickers: list[str], threshold: float = 3.0) -> set[str]:
    """
    필터7: 최근 5일 평균 거래량 / 최근 60일 평균 거래량 ≥ threshold 이면 제거.
    통과 종목(이상 없는 종목) set 반환.
    """
    passed = set()
    start = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
    for ticker in tickers:
        vol = get_volume_series(ticker, start=start)
        if vol is None or len(vol) < 65:
            passed.add(ticker)  # 데이터 부족 → 관대하게 통과
            continue
        avg5 = vol.iloc[-5:].mean()
        avg60 = vol.iloc[-60:].mean()
        if avg60 == 0 or (avg5 / avg60) < threshold:
            passed.add(ticker)

    return passed


# ── 메인 유니버스 함수 ────────────────────────────────────────────────────────

def build_universe(
    apply_fin_filters: bool = True,
    as_of_year: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    전체 유니버스 필터링 파이프라인.
    apply_fin_filters=False → 필터5·6 생략 (백테스트 속도용).
    """

    def log(msg):
        if verbose:
            print(msg)

    # 기본 종목 리스트
    df = fdr.StockListing("KRX")
    log(f"전체: {len(df)}개")

    # 필터1: 시가총액 ≥ 500억
    df = df[df["Marcap"] >= 50_000_000_000].copy()
    log(f"필터1 (시총 500억↑): {len(df)}개")

    # 필터2: 우선주 제거
    df = df[df["Code"].str.endswith("0")]
    log(f"필터2 (우선주 제거): {len(df)}개")

    # 필터3: 스팩 제거
    df = df[~df["Name"].str.contains("스팩|SPAC", case=False, na=False)]
    log(f"필터3 (스팩 제거): {len(df)}개")

    # 필터4: 금융업 제거
    금융_키워드 = ["은행", "증권", "보험", "카드", "캐피탈", "저축은행", "투자", "생명"]
    pattern = "|".join(금융_키워드)
    df = df[~df["Name"].str.contains(pattern, na=False)]
    log(f"필터4 (금융업 제거): {len(df)}개")

    tickers = df["Code"].tolist()

    if apply_fin_filters:
        # 필터5: 2년 연속 흑자
        log("필터5 (2년 연속 흑자) 계산 중...")
        profit_pass = filter_profit(tickers, as_of_year)
        df = df[df["Code"].isin(profit_pass)]
        log(f"필터5 결과: {len(df)}개")

        # 필터6: 부채비율
        log("필터6 (부채비율 ≤ 200%) 계산 중...")
        debt_pass = filter_debt_ratio(df["Code"].tolist())
        df = df[df["Code"].isin(debt_pass)]
        log(f"필터6 결과: {len(df)}개")

    # 필터7: 이상 거래량
    log("필터7 (이상 거래량) 계산 중...")
    vol_pass = filter_volume_spike(df["Code"].tolist())
    df = df[df["Code"].isin(vol_pass)]
    log(f"필터7 결과: {len(df)}개")

    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    universe = build_universe(apply_fin_filters=False)
    print(universe[["Code", "Name", "Marcap", "WI26"]].head(20))
