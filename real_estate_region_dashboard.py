"""
서울/부산/경기 부동산 상대강도 대시보드
========================================
데이터: KB부동산 데이터허브 (아파트 주간 매매/전세 가격지수)
실행: streamlit run real_estate_region_dashboard.py
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

from reb_realestate_api import (
    KbApiError,
    fetch_kb_all,
    filter_by_upper_region,
    find_benchmark_column,
    pivot_region_wide,
)

# ============================================
# 페이지 설정
# ============================================
st.set_page_config(
    page_title="서울/부산/경기 부동산 상대강도",
    page_icon="🏘️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# 기본 설정
# ============================================
PERIOD_OPTIONS = {
    "2주": 2,
    "1개월": 4,
    "2개월": 8,
    "3개월": 13,
    "4개월": 17,
    "6개월": 26,
    "9개월": 39,
    "1년": 52,
    "1년 3개월": 65,
    "1년 6개월": 78,
    "2년": 104,
    "3년": 156,
    "4년": 208,
    "5년": 260,
    "6년": 312,
    "7년": 364,
    "8년": 416,
    "9년": 468,
    "10년": 520,
}

CITY_OPTIONS = {
    "서울": {"benchmark": "서울 평균", "emoji": "🏙️", "color": "#00FF7F"},
    "부산": {"benchmark": "부산 평균", "emoji": "🌊", "color": "#FF6B6B"},
    "경기": {"benchmark": "경기 평균", "emoji": "🌿", "color": "#00BFFF"},
}

TRADE_OPTIONS = {
    "매매": "01",
    "전세": "02",
    "전세비율": None,
}

REGION_PALETTE = [
    "#E74C3C", "#3498DB", "#9B59B6", "#E67E22", "#1ABC9C",
    "#FFD93D", "#34495E", "#27AE60", "#E91E63", "#795548",
    "#8D6E63", "#00BCD4", "#FF5722", "#FFC107", "#9E9E9E",
    "#607D8B", "#4E342E", "#78909C", "#FF7043", "#FF69B4",
    "#9C27B0", "#03A9F4", "#8BC34A", "#673AB7", "#00ACC1",
    "#F44336",
]

LINE_STYLES = {
    "solid": "실선",
    "dash": "점선",
    "dot": "도트",
    "dashdot": "점선+도트",
}

INDEX_TICKERS = {
    "KOSPI": "^KS11",
    "KOSDAQ": "^KQ11",
    "다우": "^DJI",
    "S&P500": "^GSPC",
    "나스닥": "^IXIC",
}

INDEX_COLORS = {
    "KOSPI": "#FFD700",
    "KOSDAQ": "#FF8C00",
    "다우": "#4169E1",
    "S&P500": "#32CD32",
    "나스닥": "#DA70D6",
}


# ============================================
# 유틸 함수
# ============================================

def normalize_data(df, method='rebase100'):
    if df.empty:
        return df
    first_valid = df.apply(lambda x: x.dropna().iloc[0] if len(x.dropna()) > 0 else 1)
    if method == 'rebase100':
        return ((df / first_valid) * 100).round(1)
    else:
        return (((df / first_valid) - 1) * 100).round(1)


def calculate_relative_strength(df, benchmark_col='서울 평균'):
    if benchmark_col not in df.columns:
        return pd.DataFrame()
    result = pd.DataFrame(index=df.index)
    bench_first = df[benchmark_col].dropna().iloc[0] if len(df[benchmark_col].dropna()) > 0 else 1
    bench_return = ((df[benchmark_col] / bench_first) - 1) * 100
    for col in df.columns:
        if col != benchmark_col:
            first_val = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else 1
            region_return = ((df[col] / first_val) - 1) * 100
            result[col] = (region_return - bench_return).round(1)
    return result


def build_region_color_map(region_cols):
    region_cols_sorted = sorted(region_cols)
    return {
        col: REGION_PALETTE[i % len(REGION_PALETTE)]
        for i, col in enumerate(region_cols_sorted)
    }


def build_benchmark_series(df_wide, city):
    benchmark_label = CITY_OPTIONS[city]['benchmark']
    benchmark_col = find_benchmark_column(list(df_wide.columns), city)
    if benchmark_col:
        benchmark_series = df_wide[benchmark_col].copy()
        if benchmark_col != benchmark_label:
            df_wide = df_wide.drop(columns=[benchmark_col])
    else:
        benchmark_series = df_wide.mean(axis=1)
    df_wide[benchmark_label] = benchmark_series
    return df_wide, benchmark_label


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_indices(start_date: str, end_date: str) -> pd.DataFrame:
    """yfinance로 주요 지수 일간 종가 조회."""
    if not HAS_YFINANCE:
        return pd.DataFrame()
    dfs = {}
    for name, ticker in INDEX_TICKERS.items():
        try:
            data = yf.download(
                ticker, start=start_date, end=end_date,
                interval='1d', progress=False, auto_adjust=True,
            )
            if data.empty:
                continue
            close = data['Close']
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close.index = pd.to_datetime(close.index).tz_localize(None)
            dfs[name] = close
        except Exception:
            continue
    if not dfs:
        return pd.DataFrame()
    return pd.DataFrame(dfs).sort_index()


def align_stock_to_dates(stock_df: pd.DataFrame, target_dates) -> pd.DataFrame:
    """주가 일간 데이터를 KB 주간 날짜에 맞춤 (forward fill)."""
    if stock_df.empty:
        return pd.DataFrame(index=target_dates)
    combined = stock_df.index.union(target_dates)
    aligned = stock_df.reindex(combined).sort_index().ffill()
    return aligned.reindex(target_dates).dropna(how='all')


# ============================================
# CSS
# ============================================

CUSTOM_CSS = """
<style>
    /* ====== GLOBAL ====== */
    * { -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; }
    .stApp { background-color: #0D0D0E !important; }
    .main .block-container { padding: 1rem 2rem; max-width: 1400px; }

    /* ====== SIDEBAR ====== */
    section[data-testid="stSidebar"] {
        width: 260px !important;
        background: #111113 !important;
        border-right: 1px solid rgba(255,255,255,0.08) !important;
    }
    div[data-testid="stSidebarContent"] { padding: 6px 12px; }
    div[data-testid="stSidebarContent"] p strong {
        color: #777 !important; font-size: 14px !important; line-height: 20px !important;
        font-weight: 600 !important;
    }
    div[data-testid="stSidebarContent"] hr {
        margin: 4px 0 !important; border-color: rgba(255,255,255,0.06);
    }

    /* ====== TABS ====== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0; background: transparent;
        border-bottom: 1px solid rgba(255,255,255,0.08); border-radius: 0; padding: 0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px; font-weight: 500; font-size: 13px; border-radius: 0;
        color: #666; border-bottom: 2px solid transparent;
        transition: color 0.15s ease; background: transparent !important;
    }
    .stTabs [data-baseweb="tab"]:hover { color: #9B9B9B; background: transparent !important; }
    .stTabs [aria-selected="true"] {
        color: #EDEDED !important; border-bottom-color: #787EE7 !important;
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { background-color: #787EE7 !important; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* ====== RADIO — 전역 통일 (사이드바 + 메인 영역 동일) ====== */
    .stRadio > div { gap: 0px !important; }
    .stRadio [data-testid="stWidgetLabel"] { display: none !important; }
    .stRadio label {
        padding: 3px 10px !important; border-radius: 6px !important;
        font-size: 11px !important; font-weight: 500 !important;
        line-height: 14px !important; min-height: 26px !important;
        display: flex !important; align-items: center !important;
        background: transparent; border: none; transition: all 0.12s ease;
    }
    .stRadio label p, .stRadio label span, .stRadio label div {
        font-size: 11px !important; line-height: 14px !important;
    }
    .stRadio label:hover { background: rgba(255,255,255,0.04); }
    .stRadio label[data-checked="true"] {
        background: rgba(120,126,231,0.12) !important; color: #EDEDED !important;
    }

    /* ====== EXPANDER ====== */
    div[data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.06); background: transparent;
        border-radius: 8px; margin-bottom: 0px !important;
    }
    div[data-testid="stExpander"] details summary {
        padding: 3px 8px !important; min-height: 28px !important;
    }
    div[data-testid="stExpander"] details summary p,
    div[data-testid="stExpander"] details summary span {
        font-size: 12px !important; font-weight: 500 !important;
        line-height: 16px !important; color: #9B9B9B !important;
    }

    /* ====== CHECKBOX ====== */
    .stCheckbox { padding: 0 !important; margin: 0 !important; min-height: 20px !important; }
    .stCheckbox label {
        font-size: 11px !important; font-weight: 500 !important;
        line-height: 14px !important; padding: 2px 10px !important;
        gap: 6px !important; min-height: 26px !important;
        display: flex !important; align-items: center !important;
        border-radius: 6px; transition: background 0.12s ease;
    }
    .stCheckbox label:hover { background: rgba(255,255,255,0.04); }
    .stCheckbox label span, .stCheckbox label p {
        font-size: 11px !important; line-height: 14px !important; margin: 0 !important;
    }
    .stCheckbox label div[data-testid="stCheckboxIcon"] {
        width: 14px !important; height: 14px !important; min-width: 14px !important;
    }
    div[data-testid="stExpander"] [data-testid="stVerticalBlockBorderWrapper"] {
        padding: 2px 6px 2px 6px !important;
    }

    /* ====== MULTISELECT ====== */
    .stMultiSelect [data-baseweb="tag"] {
        background: transparent; border: 1px solid rgba(255,255,255,0.12);
        border-radius: 6px; font-size: 11px; height: 24px; line-height: 24px;
    }
    .stMultiSelect [data-baseweb="input"] { font-size: 13px !important; }

    /* ====== METRIC ====== */
    div[data-testid="stMetric"] {
        background: #161618; border-radius: 8px; padding: 16px 20px;
        border: 1px solid rgba(255,255,255,0.08); box-shadow: none;
    }
    div[data-testid="stMetric"] label {
        font-size: 11px; color: #666 !important; text-transform: uppercase;
        letter-spacing: 0.5px; font-weight: 500;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 20px; font-weight: 600; color: #EDEDED;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] { font-size: 12px; }

    /* ====== DATAFRAME ====== */
    .stDataFrame {
        border-radius: 8px; overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
    }

    /* ====== BUTTON ====== */
    .stButton button {
        border-radius: 6px; font-weight: 500; font-size: 11px !important; height: 28px;
        padding: 0 12px; border: 1px solid rgba(255,255,255,0.08);
        background: rgba(255,255,255,0.03); color: #9B9B9B; transition: all 0.12s ease;
        line-height: 14px !important;
    }
    .stButton button p, .stButton button span, .stButton button div {
        font-size: 11px !important; line-height: 14px !important; font-weight: 500 !important;
    }
    .stButton button:hover {
        background: rgba(255,255,255,0.06); border-color: rgba(255,255,255,0.12);
        color: #EDEDED;
    }

    /* ====== DROPDOWN ====== */
    [data-baseweb="menu"] [role="option"],
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="menu"] li,
    [data-baseweb="select"] [role="option"],
    ul[role="listbox"] li {
        font-size: 11px !important; padding: 4px 10px !important;
        min-height: 26px !important; line-height: 14px !important;
    }
    [data-baseweb="popover"], [data-baseweb="menu"] { font-size: 11px !important; }

    /* ====== EXPANDER LIST ====== */
    div[data-testid="stExpander"] [data-testid="stVerticalBlock"] > div { gap: 0px !important; }
    div[data-testid="stExpander"] .stCheckbox { min-height: 18px !important; }
    div[data-testid="stExpander"] .stCheckbox label {
        min-height: 22px !important; padding: 1px 8px !important;
    }

    /* ====== FORM ====== */
    .stSlider { padding-top: 0 !important; margin-bottom: -4px !important; }
    .stSlider label { font-size: 10px !important; font-weight: 500 !important; color: #555 !important; }
    .stSelectbox label { font-size: 10px !important; font-weight: 500 !important; color: #555 !important; }
    .stSelectbox [data-baseweb="select"] { font-size: 11px !important; }
    .stSelectbox [data-baseweb="select"] > div { min-height: 26px !important; border-radius: 6px !important; }
    .stTextInput input { height: 26px !important; font-size: 11px !important; border-radius: 6px !important; }

    /* ====== SIDEBAR DENSITY ====== */
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div { gap: 0px !important; }
    section[data-testid="stSidebar"] .stMarkdown { margin-bottom: 2px !important; }
    section[data-testid="stSidebar"] .stMarkdown p { font-size: 13px !important; line-height: 18px !important; }

    /* ====== ACCENT COLOR ====== */
    [data-baseweb="radio"] div[aria-checked="true"] > div:first-child,
    [data-baseweb="radio"] [aria-checked="true"] > div:first-child,
    [role="radio"][aria-checked="true"] > div:first-child,
    [role="radio"][aria-checked="true"] > div > div {
        background-color: #787EE7 !important; border-color: #787EE7 !important;
    }
    [data-baseweb="radio"] div:not([aria-checked="true"]) > div:first-child,
    [role="radio"]:not([aria-checked="true"]) > div:first-child {
        border-color: rgba(255,255,255,0.2) !important;
    }
    .stCheckbox svg { fill: #787EE7 !important; }
    [data-baseweb="checkbox"] [aria-checked="true"] > span:first-child,
    [data-baseweb="checkbox"] [aria-checked="true"] > div:first-child,
    [role="checkbox"][aria-checked="true"] > span:first-child {
        background-color: #787EE7 !important; border-color: #787EE7 !important;
    }
    [data-baseweb="checkbox"] span:first-child,
    [data-baseweb="checkbox"] > div:first-child {
        border-color: rgba(255,255,255,0.2) !important; border-radius: 4px !important;
    }
    .stSlider [data-baseweb="slider"] div[role="slider"] { background-color: #787EE7 !important; }
    .stSlider [data-testid="stThumbValue"] { color: #787EE7 !important; }
    .stMultiSelect [data-baseweb="tag"] svg { fill: #787EE7 !important; }
    [style*="rgb(255, 75, 75)"] { color: #787EE7 !important; }
    [style*="background-color: rgb(255, 75, 75)"] { background-color: #787EE7 !important; }
    [style*="border-color: rgb(255, 75, 75)"] { border-color: #787EE7 !important; }

    /* ====== SCROLLBAR ====== */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.15); }
</style>
"""


# ============================================
# 메인 앱
# ============================================

def main():
    # ========== 사이드바 설정 ==========
    with st.sidebar:
        with st.expander("**📅 기간**", expanded=False):
            period_name = st.radio(
                "기간", options=list(PERIOD_OPTIONS.keys()),
                index=7, label_visibility="collapsed"
            )
        period_weeks = PERIOD_OPTIONS[period_name]

        st.divider()

        st.markdown("**📐 표준화 방법**")
        normalize_method = st.radio(
            "방식", options=['rebase100', 'return'],
            format_func=lambda x: "시작=100" if x == 'rebase100' else "수익률%",
            horizontal=True, index=1, label_visibility="collapsed"
        )

        st.divider()

        st.markdown("**🎨 선 스타일**")
        region_line_width = st.slider("두께", 1, 4, 1, key="region_width")
        region_line_style = st.selectbox(
            "스타일", options=list(LINE_STYLES.keys()),
            format_func=lambda x: LINE_STYLES[x], index=2, key="region_style"
        )

        st.divider()

        st.markdown("**📊 지역**")
        city_name = st.radio(
            "시", options=list(CITY_OPTIONS.keys()),
            horizontal=True, index=0, label_visibility="collapsed"
        )
        city_info = CITY_OPTIONS[city_name]

        st.divider()

        st.markdown("**💰 가격유형**")
        trade_name = st.radio(
            "유형", options=list(TRADE_OPTIONS.keys()),
            horizontal=True, index=0, label_visibility="collapsed"
        )

        st.divider()

        # 데이터 갱신 버튼
        st.markdown("**💾 KB부동산 데이터**")
        force_refresh = st.button("🔄 데이터 갱신", use_container_width=True)

    # ========== 데이터 수집 ==========
    trade_label = trade_name
    with st.spinner("📡 KB부동산 데이터 로딩..."):
        try:
            if trade_name == "전세비율":
                df_long_sale = fetch_kb_all(trade_type="01", force_refresh=force_refresh)
                df_long_jeonse = fetch_kb_all(trade_type="02", force_refresh=force_refresh)
                df_long = df_long_sale  # date range 참조용
            else:
                trade_code = TRADE_OPTIONS[trade_name]
                df_long = fetch_kb_all(trade_type=trade_code, force_refresh=force_refresh)
        except KbApiError as exc:
            st.error(f"❌ 데이터 로딩 실패: {exc}")
            st.stop()

    if df_long.empty:
        st.warning("⚠️ 데이터가 비어 있습니다.")
        st.stop()

    # 시 필터 + 피벗
    if trade_name == "전세비율":
        df_sale_city = filter_by_upper_region(df_long_sale, city_name)
        df_jeonse_city = filter_by_upper_region(df_long_jeonse, city_name)
        wide_sale = pivot_region_wide(df_sale_city)
        wide_jeonse = pivot_region_wide(df_jeonse_city)
        common_cols = wide_sale.columns.intersection(wide_jeonse.columns)
        common_idx = wide_sale.index.intersection(wide_jeonse.index)
        if common_cols.empty or common_idx.empty:
            st.warning("⚠️ 전세비율 계산을 위한 데이터가 부족합니다.")
            st.stop()
        df_wide = (wide_jeonse.loc[common_idx, common_cols] / wide_sale.loc[common_idx, common_cols] * 100).round(2)
    else:
        df_city = filter_by_upper_region(df_long, city_name)
        if df_city.empty:
            df_city = df_long.copy()
        df_wide = pivot_region_wide(df_city)

    if df_wide.empty:
        st.warning("⚠️ 데이터가 비어 있습니다.")
        st.stop()

    df_wide, bench_name = build_benchmark_series(df_wide, city_name)

    all_regions = [c for c in df_wide.columns if c != bench_name and "평균" not in str(c)]
    if not all_regions:
        st.warning("⚠️ 지역 데이터가 없습니다.")
        st.stop()

    # ========== 사이드바: 지역 선택 ==========
    with st.sidebar:
        st.divider()
        st.markdown("**🏘️ 지역 선택**")

        if 'last_city' not in st.session_state:
            st.session_state.last_city = city_name
        if st.session_state.last_city != city_name:
            st.session_state.selected_regions = all_regions
            st.session_state.last_city = city_name

        if 'selected_regions' not in st.session_state:
            st.session_state.selected_regions = all_regions

        valid_regions = [r for r in st.session_state.selected_regions if r in all_regions]
        if not valid_regions:
            valid_regions = all_regions

        selected_regions = st.multiselect(
            "지역", options=all_regions, default=valid_regions,
            label_visibility="collapsed"
        )
        st.session_state.selected_regions = selected_regions

    if not selected_regions:
        st.warning("⚠️ 지역을 최소 1개 이상 선택해주세요.")
        st.stop()

    # 컬럼명에 그룹 표시 추가
    region_display_map = {r: f"[{city_name}]{r}" for r in selected_regions}
    df_selected = df_wide[selected_regions + [bench_name]].copy()
    df_selected = df_selected.rename(columns=region_display_map)

    all_data = df_selected.ffill().bfill()

    # 기간 윈도우 (주간 데이터)
    window_len = period_weeks + 1
    all_data = all_data.tail(window_len)

    if all_data.empty or len(all_data) < 2:
        st.warning("⚠️ 데이터가 부족합니다.")
        st.stop()

    region_color_map = build_region_color_map([c for c in all_data.columns if c != bench_name])

    # ========== 다른 지역 평균 데이터 ==========
    other_city_avg = {}
    OTHER_CITY_COLORS = {
        "서울": "#00FF7F",
        "부산": "#FF6B6B",
        "경기": "#00BFFF",
    }
    for other_city in CITY_OPTIONS:
        if other_city == city_name:
            continue
        try:
            if trade_name == "전세비율":
                oc_sale = filter_by_upper_region(df_long_sale, other_city)
                oc_jeonse = filter_by_upper_region(df_long_jeonse, other_city)
                oc_ws = pivot_region_wide(oc_sale)
                oc_wj = pivot_region_wide(oc_jeonse)
                oc_cc = oc_ws.columns.intersection(oc_wj.columns)
                oc_ci = oc_ws.index.intersection(oc_wj.index)
                if not oc_cc.empty and not oc_ci.empty:
                    oc_wide = (oc_wj.loc[oc_ci, oc_cc] / oc_ws.loc[oc_ci, oc_cc] * 100).round(2)
                else:
                    continue
            else:
                oc_filtered = filter_by_upper_region(df_long, other_city)
                if oc_filtered.empty:
                    continue
                oc_wide = pivot_region_wide(oc_filtered)

            if oc_wide.empty:
                continue
            # 벤치마크(평균) 시리즈 찾기
            bench_col = find_benchmark_column(list(oc_wide.columns), other_city)
            if bench_col:
                avg_series = oc_wide[bench_col]
            else:
                avg_series = oc_wide.mean(axis=1)
            # all_data 인덱스에 맞추기
            avg_aligned = avg_series.reindex(all_data.index).ffill().bfill()
            if avg_aligned.notna().sum() > 0:
                label = f"{other_city} 평균"
                other_city_avg[label] = avg_aligned
        except Exception:
            continue

    # ========== 주가 지수 데이터 ==========
    _stock_start = (df_long['date'].min() - pd.Timedelta(days=7)).strftime('%Y-%m-%d')
    _stock_end = (df_long['date'].max() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    stock_daily = fetch_stock_indices(_stock_start, _stock_end)
    stock_aligned = align_stock_to_dates(stock_daily, all_data.index)

    # ========== 상대강도 미리 계산 ==========
    relative_df_all = calculate_relative_strength(all_data, benchmark_col=bench_name)

    outperform_cols = []
    underperform_cols = []
    for col in relative_df_all.columns:
        if len(relative_df_all[col].dropna()) > 0:
            if relative_df_all[col].dropna().iloc[-1] > 0:
                outperform_cols.append(col)
            else:
                underperform_cols.append(col)

    if 'shared_group_filter' not in st.session_state:
        st.session_state.shared_group_filter = "전체"

    # ========== CSS ==========
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ========== 타이틀 ==========
    bench_emoji = city_info['emoji']
    bench_color = city_info['color']

    # 데이터 기간 표시
    data_start = df_long['date'].min().strftime('%Y-%m-%d')
    data_end = df_long['date'].max().strftime('%Y-%m-%d')

    trade_eng = {"매매": "SALE", "전세": "JEONSE", "전세비율": "JEONSE RATIO"}[trade_name]
    st.markdown(f"""
        <div style='margin-bottom: 16px;'>
            <p style='color: #666; font-size: 11px; text-transform: uppercase; letter-spacing: 2px;
                       margin: 0 0 6px 0; font-weight: 500;'>
                KB {city_name.upper()} WEEKLY APARTMENT {trade_eng} PRICE RELATIVE STRENGTH
            </p>
            <h2 style='margin: 0; font-size: 22px; font-weight: 600; color: #EDEDED; line-height: 1.3;'>
                {bench_emoji} {city_name} 아파트 주간 {trade_name}가격 상대강도 (벤치마크: {bench_name})
            </h2>
        </div>
    """, unsafe_allow_html=True)

    norm_label = "시작=100" if normalize_method == 'rebase100' else "수익률%"
    st.markdown(f"""
        <div style='display: flex; gap: 6px; margin: 0 0 16px 0; flex-wrap: wrap;'>
            <span style='background: #161618; padding: 4px 10px; border-radius: 4px;
                         font-size: 11px; color: #9B9B9B; border: 1px solid rgba(255,255,255,0.08);'>
                KB부동산 · {data_start} ~ {data_end}
            </span>
            <span style='background: #161618; padding: 4px 10px; border-radius: 4px;
                         font-size: 11px; color: #9B9B9B; border: 1px solid rgba(255,255,255,0.08);'>
                📅 {period_name}
            </span>
            <span style='background: #161618; padding: 4px 10px; border-radius: 4px;
                         font-size: 11px; color: #9B9B9B; border: 1px solid rgba(255,255,255,0.08);'>
                📐 {norm_label}
            </span>
            <span style='background: #161618; padding: 4px 10px; border-radius: 4px;
                         font-size: 11px; color: #9B9B9B; border: 1px solid rgba(255,255,255,0.08);'>
                💰 {trade_name}
            </span>
            <span style='background: #161618; padding: 4px 10px; border-radius: 4px;
                         font-size: 11px; color: #9B9B9B; border: 1px solid rgba(255,255,255,0.08);'>
                🏘️ {len(selected_regions)}개 지역
            </span>
        </div>
    """, unsafe_allow_html=True)

    # ========== 탭 구성 ==========
    tab1, tab2, tab3 = st.tabs(["📈 표준화 차트", "📊 상대강도 차트", "📋 랭킹표"])

    # ========== 탭1: 표준화 차트 ==========
    with tab1:
        normalized = normalize_data(all_data, normalize_method)
        available_cols = [c for c in normalized.columns if c != bench_name]

        col1, col2 = st.columns([1, 5])

        with col1:
            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:0 0 8px 0;'>BENCHMARK</p>", unsafe_allow_html=True)
            show_bench = st.checkbox(f"{bench_emoji} {bench_name}", value=True, key="show_bench_main")

            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:16px 0 8px 0;'>GROUP FILTER</p>", unsafe_allow_html=True)
            filter_options = ["전체", "🔥 주도", "❄️ 소외"]
            current_idx = filter_options.index(st.session_state.shared_group_filter) if st.session_state.shared_group_filter in filter_options else 0

            group_filter = st.radio(
                "필터", options=filter_options, horizontal=True,
                index=current_idx, key="group_filter_tab1", label_visibility="collapsed"
            )
            st.session_state.shared_group_filter = group_filter

            if group_filter == "🔥 주도":
                filtered_cols = [c for c in available_cols if c in outperform_cols]
                st.caption(f"🔥 {len(filtered_cols)}개 지역")
            elif group_filter == "❄️ 소외":
                filtered_cols = [c for c in available_cols if c in underperform_cols]
                st.caption(f"❄️ {len(filtered_cols)}개 지역")
            else:
                filtered_cols = available_cols
                st.caption(f"전체 {len(filtered_cols)}개 지역")

            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:16px 0 8px 0;'>REGIONS</p>", unsafe_allow_html=True)

            selected_items = []
            with st.expander(f"{city_name} 지역", expanded=True):
                for idx, col in enumerate(filtered_cols):
                    region_name = col.split(']')[-1] if ']' in col else col
                    status_icon = "🔥" if col in outperform_cols else "❄️"
                    unique_key = f"chk_{city_name}_{region_name}_{idx}"
                    if st.checkbox(f"{status_icon} {region_name}", value=True, key=unique_key):
                        selected_items.append(col)

            st.session_state.selected_items = selected_items

            # 대표지수 선택
            selected_indices_t1 = []
            selected_city_avg_t1 = []
            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:16px 0 8px 0;'>INDICES</p>", unsafe_allow_html=True)
            with st.expander("대표지수", expanded=False):
                # 다른 지역 평균
                for avg_label in other_city_avg:
                    oc_name = avg_label.replace(" 평균", "")
                    oc_emoji = CITY_OPTIONS.get(oc_name, {}).get("emoji", "🏠")
                    if st.checkbox(f"{oc_emoji} {avg_label}", value=False, key=f"cavg_{avg_label}_t1"):
                        selected_city_avg_t1.append(avg_label)
                # 주가 지수
                if HAS_YFINANCE and not stock_aligned.empty:
                    for idx_name in INDEX_TICKERS:
                        if idx_name in stock_aligned.columns:
                            if st.checkbox(f"📊 {idx_name}", value=False, key=f"idx_{idx_name}_t1"):
                                selected_indices_t1.append(idx_name)

        with col2:
            fig = go.Figure()

            if show_bench:
                fig.add_trace(go.Scatter(
                    x=normalized.index, y=normalized[bench_name],
                    name=f'_{bench_name}_always',
                    line=dict(color=bench_color, width=4, dash='solid'),
                    hoverinfo='skip', showlegend=False
                ))
                fig.add_trace(go.Scatter(
                    x=normalized.index, y=normalized[bench_name],
                    name=f'{bench_emoji} {bench_name}',
                    line=dict(color=bench_color, width=4, dash='solid'),
                    hovertemplate=f'%{{x|%Y-%m-%d}}<br>{bench_name}: %{{y:.1f}}<extra></extra>'
                ))

            for col in selected_items:
                color = region_color_map.get(col, '#888888')
                fig.add_trace(go.Scatter(
                    x=normalized.index, y=normalized[col], name=col,
                    line=dict(color=color, width=region_line_width, dash=region_line_style),
                    hovertemplate=f'%{{x|%Y-%m-%d}}<br>{col}: %{{y:.1f}}<extra></extra>'
                ))

            # 다른 지역 평균 오버레이
            for avg_label in selected_city_avg_t1:
                avg_s = other_city_avg[avg_label]
                avg_df = pd.DataFrame({avg_label: avg_s})
                avg_norm = normalize_data(avg_df, normalize_method)
                oc_name = avg_label.replace(" 평균", "")
                oc_color = OTHER_CITY_COLORS.get(oc_name, '#AAAAAA')
                oc_emoji = CITY_OPTIONS.get(oc_name, {}).get("emoji", "🏠")
                fig.add_trace(go.Scatter(
                    x=avg_norm.index, y=avg_norm[avg_label],
                    name=f'{oc_emoji} {avg_label}',
                    line=dict(color=oc_color, width=2, dash='solid'),
                    hovertemplate=f'%{{x|%Y-%m-%d}}<br>{avg_label}: %{{y:.1f}}<extra></extra>'
                ))

            # 주가 지수 오버레이
            if selected_indices_t1 and not stock_aligned.empty:
                stock_sel = stock_aligned[[c for c in selected_indices_t1 if c in stock_aligned.columns]]
                if not stock_sel.empty:
                    stock_norm = normalize_data(stock_sel, normalize_method)
                    for idx_name in stock_norm.columns:
                        ic = INDEX_COLORS.get(idx_name, '#FFFFFF')
                        fig.add_trace(go.Scatter(
                            x=stock_norm.index, y=stock_norm[idx_name],
                            name=f'📊 {idx_name}',
                            line=dict(color=ic, width=2, dash='solid'),
                            hovertemplate=f'%{{x|%Y-%m-%d}}<br>{idx_name}: %{{y:.1f}}<extra></extra>'
                        ))

            baseline = 100 if normalize_method == 'rebase100' else 0
            fig.add_hline(y=baseline, line_dash="dash", line_color="rgba(255,255,255,0.12)", opacity=0.5)

            y_title = "지수 (시작=100)" if normalize_method == 'rebase100' else "수익률 (%)"
            fig.update_layout(
                height=520, margin=dict(l=10, r=10, t=50, b=40),
                xaxis_title="", yaxis_title=y_title,
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11, color='#9B9B9B'), bgcolor="rgba(0,0,0,0)",
                    itemclick='toggle', itemdoubleclick='toggleothers'
                ),
                hovermode='closest', template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12, color='#666'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.04)', showgrid=True, zeroline=False),
                yaxis=dict(gridcolor='rgba(255,255,255,0.04)', showgrid=True, zeroline=False),
            )

            st.plotly_chart(fig, use_container_width=True, config={
                'displayModeBar': True, 'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            })

    # ========== 탭2: 상대강도 차트 ==========
    with tab2:
        tab_selected = st.session_state.get('selected_items', [])
        if not tab_selected:
            tab_selected = available_cols[:6]

        col1_t2, col2_t2 = st.columns([1, 5])

        with col1_t2:
            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:0 0 8px 0;'>GROUP FILTER</p>", unsafe_allow_html=True)
            filter_options = ["전체", "🔥 주도", "❄️ 소외"]
            current_idx = filter_options.index(st.session_state.shared_group_filter) if st.session_state.shared_group_filter in filter_options else 0

            group_filter_tab2 = st.radio(
                "필터", options=filter_options, horizontal=True,
                index=current_idx, key="group_filter_tab2", label_visibility="collapsed"
            )
            st.session_state.shared_group_filter = group_filter_tab2

            if group_filter_tab2 == "🔥 주도":
                tab_selected = [c for c in tab_selected if c in outperform_cols]
                st.caption(f"🔥 {len(tab_selected)}개 지역")
            elif group_filter_tab2 == "❄️ 소외":
                tab_selected = [c for c in tab_selected if c in underperform_cols]
                st.caption(f"❄️ {len(tab_selected)}개 지역")
            else:
                st.caption(f"전체 {len(tab_selected)}개 지역")

            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:20px 0 8px 0;'>RELATIVE STRENGTH</p>", unsafe_allow_html=True)
            st.markdown(f"""
                <div style='font-size:11px; color:#666; line-height:1.8;'>
                <span style='color:{bench_color};'>● 0선</span> = {bench_name}<br>
                <span style='color:#4ade80;'>▲ 양수</span> = 아웃퍼폼<br>
                <span style='color:#f87171;'>▼ 음수</span> = 언더퍼폼
                </div>
            """, unsafe_allow_html=True)

            # 대표지수 선택
            selected_indices_t2 = []
            selected_city_avg_t2 = []
            st.markdown("<p style='font-size:10px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:#666; margin:16px 0 8px 0;'>INDICES</p>", unsafe_allow_html=True)
            with st.expander("대표지수", expanded=False):
                # 다른 지역 평균
                for avg_label in other_city_avg:
                    oc_name = avg_label.replace(" 평균", "")
                    oc_emoji = CITY_OPTIONS.get(oc_name, {}).get("emoji", "🏠")
                    if st.checkbox(f"{oc_emoji} {avg_label}", value=False, key=f"cavg_{avg_label}_t2"):
                        selected_city_avg_t2.append(avg_label)
                # 주가 지수
                if HAS_YFINANCE and not stock_aligned.empty:
                    for idx_name in INDEX_TICKERS:
                        if idx_name in stock_aligned.columns:
                            if st.checkbox(f"📊 {idx_name}", value=False, key=f"idx_{idx_name}_t2"):
                                selected_indices_t2.append(idx_name)

        with col2_t2:
            filtered_data = all_data[[bench_name] + [c for c in tab_selected if c in all_data.columns]]
            relative_df = calculate_relative_strength(filtered_data, benchmark_col=bench_name)

            if not relative_df.empty:
                fig2 = go.Figure()

                for col in relative_df.columns:
                    color = region_color_map.get(col, '#888888')
                    fig2.add_trace(go.Scatter(
                        x=relative_df.index, y=relative_df[col], name=col,
                        line=dict(color=color, width=region_line_width, dash=region_line_style),
                        hovertemplate=f'%{{x|%Y-%m-%d}}<br>{col}: %{{y:+.1f}}%p<extra></extra>'
                    ))

                # 다른 지역 평균 상대강도 오버레이
                if selected_city_avg_t2:
                    bench_first_rs = all_data[bench_name].dropna().iloc[0] if len(all_data[bench_name].dropna()) > 0 else 1
                    bench_return_rs = ((all_data[bench_name] / bench_first_rs) - 1) * 100
                    for avg_label in selected_city_avg_t2:
                        avg_s = other_city_avg[avg_label]
                        avg_first = avg_s.dropna().iloc[0] if len(avg_s.dropna()) > 0 else 1
                        avg_return = ((avg_s / avg_first) - 1) * 100
                        avg_rel = (avg_return - bench_return_rs).round(1)
                        oc_name = avg_label.replace(" 평균", "")
                        oc_color = OTHER_CITY_COLORS.get(oc_name, '#AAAAAA')
                        oc_emoji = CITY_OPTIONS.get(oc_name, {}).get("emoji", "🏠")
                        fig2.add_trace(go.Scatter(
                            x=avg_rel.index, y=avg_rel,
                            name=f'{oc_emoji} {avg_label}',
                            line=dict(color=oc_color, width=2, dash='solid'),
                            hovertemplate=f'%{{x|%Y-%m-%d}}<br>{avg_label}: %{{y:+.1f}}%p<extra></extra>'
                        ))

                # 주가 지수 상대강도 오버레이
                if selected_indices_t2 and not stock_aligned.empty:
                    bench_first = all_data[bench_name].dropna().iloc[0] if len(all_data[bench_name].dropna()) > 0 else 1
                    bench_return = ((all_data[bench_name] / bench_first) - 1) * 100
                    for idx_name in selected_indices_t2:
                        if idx_name in stock_aligned.columns:
                            s_col = stock_aligned[idx_name].dropna()
                            if len(s_col) > 0:
                                s_first = s_col.iloc[0]
                                s_return = ((stock_aligned[idx_name] / s_first) - 1) * 100
                                s_rel = (s_return - bench_return).round(1)
                                ic = INDEX_COLORS.get(idx_name, '#FFFFFF')
                                fig2.add_trace(go.Scatter(
                                    x=s_rel.index, y=s_rel,
                                    name=f'📊 {idx_name}',
                                    line=dict(color=ic, width=2, dash='solid'),
                                    hovertemplate=f'%{{x|%Y-%m-%d}}<br>{idx_name}: %{{y:+.1f}}%p<extra></extra>'
                                ))

                fig2.add_hline(y=0, line_dash="solid", line_color=bench_color, line_width=2)

                max_val = relative_df.max().max() if not relative_df.empty else 10
                min_val = relative_df.min().min() if not relative_df.empty else -10
                fig2.add_hrect(y0=0, y1=max_val * 1.1 if max_val > 0 else 10,
                              fillcolor="green", opacity=0.03, line_width=0)
                fig2.add_hrect(y0=min_val * 1.1 if min_val < 0 else -10, y1=0,
                              fillcolor="red", opacity=0.03, line_width=0)

                fig2.update_layout(
                    height=520, margin=dict(l=10, r=10, t=50, b=40),
                    xaxis_title="", yaxis_title="상대수익률 (%p)",
                    legend=dict(
                        orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                        font=dict(size=11, color='#9B9B9B'), bgcolor="rgba(0,0,0,0)",
                        itemclick='toggle', itemdoubleclick='toggleothers'
                    ),
                    hovermode='closest', template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(size=12, color='#666'),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.04)', showgrid=True, zeroline=False),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.04)', showgrid=True, zeroline=False),
                )

                st.plotly_chart(fig2, use_container_width=True, config={
                    'displayModeBar': True, 'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
                })

    # ========== 탭3: 랭킹표 ==========
    with tab3:
        tab3_selected = st.session_state.get('selected_items', [])

        filtered_data_now = all_data[[bench_name] + [c for c in tab3_selected if c in all_data.columns]]
        relative_df_now = calculate_relative_strength(filtered_data_now, benchmark_col=bench_name)

        wide_all = df_wide.copy()
        wide_all = wide_all.ffill().bfill()
        wide_all = wide_all.rename(columns=region_display_map)

        prev_end_idx = len(wide_all) - window_len
        prev_start_idx = max(0, prev_end_idx - window_len)

        if prev_end_idx > prev_start_idx:
            prev_batch = wide_all.iloc[prev_start_idx:prev_end_idx]
            prev_data = prev_batch[[bench_name] + [c for c in tab3_selected if c in prev_batch.columns]]
            relative_df_prev = calculate_relative_strength(prev_data, benchmark_col=bench_name)
            has_prev_data = not prev_data.empty
        else:
            has_prev_data = False

        current_start = filtered_data_now.index[0].strftime('%Y-%m-%d') if len(filtered_data_now) > 0 else ''
        current_end = filtered_data_now.index[-1].strftime('%Y-%m-%d') if len(filtered_data_now) > 0 else ''

        if has_prev_data and len(prev_data) > 0:
            prev_start = prev_data.index[0].strftime('%Y-%m-%d')
            prev_end = prev_data.index[-1].strftime('%Y-%m-%d')
        else:
            prev_start, prev_end = '', ''

        def create_ranking_df(fdata, rel_df):
            if rel_df.empty:
                return pd.DataFrame()
            ranking_data = []
            for col in rel_df.columns:
                if col in fdata.columns:
                    region_return = (fdata[col].iloc[-1] / fdata[col].iloc[0] - 1) * 100
                    rel_return = rel_df[col].iloc[-1] if len(rel_df[col]) > 0 else 0
                    status = '🔥' if rel_return > 0 else '❄️'
                    region_name = col.split(']')[-1] if ']' in col else col
                    group = col.split('[')[1].split(']')[0] if '[' in col and ']' in col else '-'
                    ranking_data.append({
                        '지역': region_name, '권역': group,
                        '상대수익률': round(rel_return, 1),
                        '수익률': round(region_return, 1),
                        '상태': status, '_full_name': col
                    })
            df = pd.DataFrame(ranking_data)
            if df.empty:
                return df
            df = df.sort_values('상대수익률', ascending=False)
            df['순위'] = range(1, len(df) + 1)
            return df

        ranking_now = create_ranking_df(filtered_data_now, relative_df_now)

        if has_prev_data:
            ranking_prev = create_ranking_df(prev_data, relative_df_prev)
        else:
            ranking_prev = pd.DataFrame()

        if not ranking_now.empty and not ranking_prev.empty:
            prev_rank_map = dict(zip(ranking_prev['_full_name'], ranking_prev['순위']))
            rank_changes = []
            for _, row in ranking_now.iterrows():
                curr_rank = row['순위']
                prev_rank = prev_rank_map.get(row['_full_name'], curr_rank)
                change = prev_rank - curr_rank
                if change > 0:
                    rank_changes.append(f'▲{change}')
                elif change < 0:
                    rank_changes.append(f'▼{abs(change)}')
                else:
                    rank_changes.append('-')
            ranking_now['변동'] = rank_changes

        c1, c2, c3, c4 = st.columns(4)
        outperform_now = len(ranking_now[ranking_now['상대수익률'] > 0]) if not ranking_now.empty else 0
        underperform_now = len(ranking_now[ranking_now['상대수익률'] < 0]) if not ranking_now.empty else 0

        with c1:
            st.metric("🔥 아웃퍼폼", f"{outperform_now}개")
        with c2:
            st.metric("❄️ 언더퍼폼", f"{underperform_now}개")

        if not ranking_now.empty:
            best = ranking_now.iloc[0]
            worst = ranking_now.iloc[-1]
            with c3:
                st.metric("🥇 최강", best['지역'], f"{best['상대수익률']:+.1f}%p")
            with c4:
                st.metric("💀 최약", worst['지역'], f"{worst['상대수익률']:+.1f}%p")

        st.markdown("")

        def color_relative(val):
            if isinstance(val, (int, float)):
                if val > 0:
                    return 'background-color: rgba(74,222,128,0.15); color: #4ade80'
                elif val < 0:
                    return 'background-color: rgba(248,113,113,0.15); color: #f87171'
            return ''

        def color_change(val):
            if isinstance(val, str):
                if '▲' in val:
                    return 'color: #4ade80; font-weight: 600'
                elif '▼' in val:
                    return 'color: #f87171; font-weight: 600'
            return 'color: #666'

        if has_prev_data and not ranking_prev.empty:
            col_prev, col_now = st.columns(2)

            with col_prev:
                st.markdown(f"""
                    <p style='text-align:center; color:#666; font-size:11px; font-weight:500;
                              text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>
                    이전 기간 · {prev_start} ~ {prev_end}
                    </p>
                """, unsafe_allow_html=True)

                display_prev = ranking_prev[['순위', '권역', '지역', '상대수익률', '수익률', '상태']].copy()
                display_prev.index = range(1, len(display_prev) + 1)
                styled_prev = display_prev.style.applymap(
                    color_relative, subset=['상대수익률']
                ).format({'상대수익률': '{:+.1f}%p', '수익률': '{:+.1f}%'})
                st.dataframe(styled_prev, use_container_width=True, height=400)

            with col_now:
                st.markdown(f"""
                    <p style='text-align:center; color:#EDEDED; font-size:11px; font-weight:500;
                              text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>
                    현재 기간 · {current_start} ~ {current_end}
                    </p>
                """, unsafe_allow_html=True)

                display_now = ranking_now[['순위', '변동', '권역', '지역', '상대수익률', '수익률', '상태']].copy()
                display_now.index = range(1, len(display_now) + 1)
                styled_now = display_now.style.applymap(
                    color_relative, subset=['상대수익률']
                ).applymap(
                    color_change, subset=['변동']
                ).format({'상대수익률': '{:+.1f}%p', '수익률': '{:+.1f}%'})
                st.dataframe(styled_now, use_container_width=True, height=400)

        else:
            st.markdown(f"""
                <p style='text-align:center; color:#EDEDED; font-size:11px; font-weight:500;
                          text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>
                현재 기간 · {current_start} ~ {current_end}
                </p>
            """, unsafe_allow_html=True)
            st.caption("⚠️ 이전 기간 데이터가 부족하여 비교할 수 없습니다.")

            if not ranking_now.empty:
                display_now = ranking_now[['순위', '권역', '지역', '상대수익률', '수익률', '상태']].copy()
                display_now.index = range(1, len(display_now) + 1)
                styled_now = display_now.style.applymap(
                    color_relative, subset=['상대수익률']
                ).format({'상대수익률': '{:+.1f}%p', '수익률': '{:+.1f}%'})
                st.dataframe(styled_now, use_container_width=True, height=420)

    # ========== 하단 가이드 ==========
    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    with st.expander("💡 사용 가이드", expanded=False):
        st.markdown("""
        <div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; padding: 12px 0;'>
            <div>
                <p style='color: #9B9B9B; font-weight: 500; font-size: 12px; margin-bottom: 8px;'>데이터 소스</p>
                <p style='color: #666; font-size: 11px; line-height: 1.8; margin: 0;'>
                • KB부동산 데이터허브 (kbland.kr)<br>
                • 아파트 주간 매매가격지수<br>
                • 24시간 간격 자동 캐시 갱신
                </p>
            </div>
            <div>
                <p style='color: #9B9B9B; font-weight: 500; font-size: 12px; margin-bottom: 8px;'>차트 조작</p>
                <p style='color: #666; font-size: 11px; line-height: 1.8; margin: 0;'>
                • 범례 클릭: 지역 숨김/표시<br>
                • 범례 더블클릭: 해당 지역만 표시<br>
                • 드래그: 확대 / 더블클릭: 원래대로
                </p>
            </div>
            <div>
                <p style='color: #9B9B9B; font-weight: 500; font-size: 12px; margin-bottom: 8px;'>지표 설명</p>
                <p style='color: #666; font-size: 11px; line-height: 1.8; margin: 0;'>
                • 상대수익률 = 지역 - 벤치마크<br>
                • 🔥 양수 → 아웃퍼폼 (주도)<br>
                • ❄️ 음수 → 언더퍼폼 (소외)
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
