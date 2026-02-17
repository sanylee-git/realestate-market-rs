"""
KB부동산 데이터허브 아파트 매매/전세 가격지수 래퍼
===================================================
- KB land API (data-api.kbland.kr) 에서 주간 아파트 가격지수를 조회
- 매매(01) / 전세(02) 가격유형 지원
- API 키 불필요 (공개 API)
- 로컬 파일 캐시: 최초 호출 시 로컬에 parquet 저장,
  이후 실행 시 로컬 캐시를 먼저 읽고 신규 데이터만 업데이트
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ============================================================
# 상수
# ============================================================

KB_API_URL = "https://data-api.kbland.kr/bfmstat/weekMnthlyHuseTrnd/priceIndex"

KB_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "ko-KR,ko;q=0.9",
    "Referer": "https://kbland.kr/",
    "Origin": "https://kbland.kr",
}

# 지역코드
REGION_CODES: Dict[str, str] = {
    "서울": "1100000000",
    "부산": "2600000000",
    "경기": "4100000000",
}

# 가격유형 코드
TRADE_TYPE_CODES: Dict[str, str] = {
    "매매": "01",
    "전세": "02",
}

# 로컬 캐시 디렉토리
CACHE_DIR = Path(__file__).parent / ".kb_cache"


# ============================================================
# 에러 클래스
# ============================================================

class KbApiError(RuntimeError):
    pass

# 하위호환 alias
RebApiError = KbApiError


# ============================================================
# KB API 호출
# ============================================================

def _fetch_kb_price_index_raw(region_code: str, trade_type: str = "01") -> dict:
    """KB land API 에서 주간 아파트 가격지수 원본 JSON 조회."""
    params = {
        "월간주간구분코드": "02",   # 주간
        "매물종별구분": "01",       # 아파트
        "매매전세코드": trade_type,  # 01=매매, 02=전세
        "지역코드": region_code,
        "기간": "50",              # 최대 과거 데이터
    }
    try:
        res = requests.get(
            KB_API_URL, params=params, headers=KB_HEADERS,
            verify=False, timeout=20,
        )
        res.raise_for_status()
        body = res.json().get("dataBody", {})
    except Exception as exc:
        raise KbApiError(f"KB API 요청 실패: {exc}") from exc

    if str(body.get("resultCode")) != "11000":
        msg = body.get("data", {}).get("message", "알 수 없는 오류")
        raise KbApiError(f"KB API 오류: {msg}")

    return body.get("data", {})


def _parse_kb_response(raw: dict, upper_region: str) -> pd.DataFrame:
    """KB API 응답을 long-format DataFrame 으로 변환."""
    date_strs: List[str] = raw.get("날짜리스트", [])
    region_list: List[dict] = raw.get("데이터리스트", [])

    if not date_strs or not region_list:
        return pd.DataFrame(columns=["date", "upper_region", "region", "value"])

    n_dates = len(date_strs)
    dates = pd.to_datetime(date_strs, format="%Y%m%d")

    records: List[dict] = []
    for r in region_list:
        name: str = r.get("지역명", "")
        values: list = r.get("dataList", [])

        # 하위 구 단위 제외 (경기: "수원시 장안구" 등)
        if " " in name:
            continue

        for i in range(min(n_dates, len(values))):
            val = values[i]
            if val is None:
                continue
            try:
                val_f = float(val)
            except (TypeError, ValueError):
                continue
            records.append({
                "date": dates[i],
                "upper_region": upper_region,
                "region": name,
                "value": round(val_f, 2),
            })

    if not records:
        return pd.DataFrame(columns=["date", "upper_region", "region", "value"])

    df = pd.DataFrame(records)
    df = df.sort_values(["region", "date"]).reset_index(drop=True)
    return df


# ============================================================
# 로컬 캐시
# ============================================================

def _cache_path(upper_region: str, trade_type: str = "01") -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    trade_label = "sale" if trade_type == "01" else "jeonse"
    return CACHE_DIR / f"kb_weekly_{upper_region}_{trade_label}.parquet"


def _load_cache(upper_region: str, trade_type: str = "01") -> Optional[pd.DataFrame]:
    path = _cache_path(upper_region, trade_type)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        return df
    except Exception:
        return None


def _save_cache(upper_region: str, df: pd.DataFrame, trade_type: str = "01") -> None:
    path = _cache_path(upper_region, trade_type)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    except Exception:
        pass


def _cache_age_hours(upper_region: str, trade_type: str = "01") -> float:
    path = _cache_path(upper_region, trade_type)
    if not path.exists():
        return float("inf")
    age_sec = time.time() - path.stat().st_mtime
    return age_sec / 3600


# ============================================================
# 메인 데이터 조회 함수
# ============================================================

def fetch_kb_data(
    upper_region: str,
    trade_type: str = "01",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """KB 아파트 가격지수 조회 (캐시 우선).

    - trade_type: '01'=매매, '02'=전세
    - 캐시가 24시간 이내이면 캐시 반환
    - 캐시가 오래되었거나 없으면 API 호출 → 캐시 갱신
    - API 실패 시 캐시가 있으면 캐시 반환 (stale but available)
    """
    region_code = REGION_CODES.get(upper_region)
    if not region_code:
        raise KbApiError(f"지원하지 않는 지역: {upper_region}")

    cache_df = _load_cache(upper_region, trade_type)
    age = _cache_age_hours(upper_region, trade_type)

    # 캐시가 유효하고 강제 갱신이 아니면 캐시 사용
    if cache_df is not None and not cache_df.empty and age < 24 and not force_refresh:
        return cache_df

    # API 호출 시도
    try:
        raw = _fetch_kb_price_index_raw(region_code, trade_type)
        fresh_df = _parse_kb_response(raw, upper_region)
        if not fresh_df.empty:
            _save_cache(upper_region, fresh_df, trade_type)
            return fresh_df
    except KbApiError:
        # API 실패 시 캐시가 있으면 반환
        if cache_df is not None and not cache_df.empty:
            return cache_df
        raise

    # API 결과가 비어 있으면 캐시 반환
    if cache_df is not None and not cache_df.empty:
        return cache_df

    raise KbApiError(f"{upper_region} 데이터를 가져올 수 없습니다.")


def fetch_kb_all(
    trade_type: str = "01",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """전 지역 데이터를 한번에 조회."""
    frames = []
    for region_name in REGION_CODES:
        df = fetch_kb_data(region_name, trade_type=trade_type, force_refresh=force_refresh)
        frames.append(df)
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


# ============================================================
# 유틸리티 (대시보드에서 사용)
# ============================================================

def filter_by_upper_region(df_long: pd.DataFrame, upper_region: str) -> pd.DataFrame:
    if df_long.empty:
        return df_long
    if "upper_region" not in df_long.columns:
        return df_long
    return df_long[df_long["upper_region"].fillna("") == upper_region]


def pivot_region_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    if df_long.empty:
        return pd.DataFrame()
    pivot = df_long.pivot_table(index="date", columns="region", values="value", aggfunc="mean")
    pivot.index = pd.to_datetime(pivot.index).tz_localize(None)
    pivot = pivot.sort_index()
    return pivot


def find_benchmark_column(columns: List[str], city: str) -> Optional[str]:
    if not columns:
        return None
    candidates = [
        f"{city} 평균", f"{city}평균",
        f"{city} 전체", f"{city}전체",
        city,
    ]
    for cand in candidates:
        if cand in columns:
            return cand
    for col in columns:
        if city in col and "평균" in col:
            return col
    return None
