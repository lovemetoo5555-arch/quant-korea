import FinanceDataReader as fdr
import pandas as pd

# ── 전체 종목 불러오기 ────────────────────────────────────
df = fdr.StockListing('KRX')
print(f"시작: {len(df)}개")

# ── 필터 1: 시가총액 500억 이상 ──────────────────────────
df = df[df['Marcap'] >= 50_000_000_000]
print(f"필터1 (시총 500억↑): {len(df)}개")

# ── 필터 2: 우선주 제거 ───────────────────────────────────
df = df[df['Code'].str.endswith('0')]
print(f"필터2 (우선주 제거): {len(df)}개")

# ── 필터 3: 스팩 제거 ─────────────────────────────────────
df = df[~df['Name'].str.contains('스팩|SPAC', case=False, na=False)]
print(f"필터3 (스팩 제거): {len(df)}개")

# ── 필터 4: 금융업 제거 ───────────────────────────────────
금융_키워드 = ['은행', '증권', '보험', '카드', '캐피탈', '저축은행', '투자']
pattern = '|'.join(금융_키워드)
df = df[~df['Name'].str.contains(pattern, na=False)]
print(f"필터4 (금융업 제거): {len(df)}개")

print(f"\n현재 유니버스 샘플:")
print(df[['Code', 'Name', 'Market', 'Marcap']].head(10))