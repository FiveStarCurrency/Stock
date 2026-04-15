"""
멀티팩터 스코어링 + EGARCH MC 시뮬레이션 — 지정 종목 분석

main.py 는 KOSPI/KOSDAQ 시가총액 상위 유니버스를 자동 구성하지만,
main2.py 는 사용자가 직접 지정한 종목 코드(복수 가능)만 분석합니다.

실행 방법:
    python main2.py 005930 000660 035420           # 삼성전자, SK하이닉스, NAVER
    python main2.py 005930 --date 20260410         # 특정 기준일
    python main2.py 005930 000660 --sell-date 20260710   # 매도예정일 지정
    python main2.py 005930 --no-sim                # 스코어만 (시뮬레이션 스킵)
    python main2.py 005930 --sim-paths 50000       # 시뮬레이션 경로 수 변경
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import FinanceDataReader as fdr

# Score 폴더를 패키지 경로에 추가
sys.path.insert(0, str(Path(__file__).parent / "Score"))

import config as cfg
from data_collector import DataCollector
from exit_signal import EGARCHSimulator
from lambda_estimator import LambdaEstimator
from factor_timing_score import FactorTimingScorer
from momentum_score import MomentumScorer
from quality_score import QualityScorer
from value_score import ValueScorer


def _build_custom_universe(
    collector: DataCollector,
    tickers: list[str],
) -> pd.DataFrame:
    """
    사용자 지정 종목 코드로 유니버스 DataFrame을 구성합니다.
    main.py의 build_universe()와 동일한 컬럼 구조를 반환합니다.

    Returns
    -------
    pd.DataFrame  index=ticker
        columns = [종목명, 시가총액, 거래대금, 종가, 섹터]
    """
    print(f"\n[유니버스] 지정 종목 {len(tickers)}개로 유니버스 구성 중...")

    # FDR 리스팅에서 종목 정보 조회
    listing = collector._get_listing()
    listing_indexed = listing.set_index("Code")

    records = {}
    not_found = []

    for ticker in tickers:
        ticker = ticker.strip().zfill(6)  # 6자리 패딩

        if ticker in listing_indexed.index:
            row = listing_indexed.loc[ticker]
            # 중복 인덱스 대응 (동일 코드가 여러 행)
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]

            records[ticker] = {
                "종목명": row.get("Name", ticker),
                "시가총액": pd.to_numeric(row.get("Marcap", 0), errors="coerce"),
                "거래대금": pd.to_numeric(row.get("Amount", 0), errors="coerce"),
                "종가": pd.to_numeric(row.get("Close", 0), errors="coerce"),
                "섹터": row.get("Industry", "기타") or "기타",
            }
        else:
            not_found.append(ticker)

    if not_found:
        print(f"  ⚠ 미발견 종목: {not_found}")

    if not records:
        raise ValueError("유효한 종목이 없습니다. 종목 코드를 확인하세요.")

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = None

    print(f"  유니버스 구성 완료: {len(df)}종목")
    for ticker, row in df.iterrows():
        print(f"    {ticker} {row['종목명']} (섹터: {row['섹터']}, "
              f"시총: {row['시가총액']/1e8:.0f}억, 종가: {row['종가']:,.0f}원)")

    return df


def main():
    # ================================================================
    # 인자 파싱
    # ================================================================
    parser = argparse.ArgumentParser(
        description="멀티팩터 스코어링 + EGARCH MC 시뮬레이션 — 지정 종목 분석",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "사용 예시:\n"
            "  python main2.py 005930 000660 035420\n"
            "  python main2.py 005930 --date 20260410 --sell-date 20260710\n"
            "  python main2.py 005930 000660 --no-sim\n"
        ),
    )
    parser.add_argument(
        "tickers", nargs="+", type=str,
        help="분석할 종목 코드 (공백 구분, 복수 가능). 예: 005930 000660 035420",
    )
    parser.add_argument("--date",      type=str, default=None, help="기준일 (YYYYMMDD)")
    parser.add_argument("--sell-date", type=str, default=None, help="매도 예정일 (YYYYMMDD)")
    parser.add_argument("--sim-paths", type=int, default=None, help="MC 시뮬레이션 경로 수 (기본: 10,000)")
    parser.add_argument("--no-sim",    action="store_true",    help="MC 시뮬레이션 스킵 (스코어만)")
    parser.add_argument(
        "--sort", type=str, default="vmqt",
        choices=["value", "momentum", "quality", "timing", "vm", "vmq", "vmqt"],
        help="정렬 기준 (기본: vmqt)",
    )
    args = parser.parse_args()

    # 종목 코드 정규화 (6자리 패딩)
    tickers_input = [t.strip().zfill(6) for t in args.tickers]

    start_time = time.time()

    print("=" * 60)
    print("  멀티팩터 스코어링 — 지정 종목 분석")
    print(f"  대상: {', '.join(tickers_input)}")
    print("=" * 60)

    # ================================================================
    # 1. 데이터 수집
    # ================================================================
    collector = DataCollector(base_date=args.date)

    # 지정 종목으로 유니버스 구성
    universe = _build_custom_universe(collector, tickers_input)
    tickers = universe.index.tolist()

    # 주가 데이터는 EGARCH에 충분한 기간이 필요 → 최대 60개월
    prices_months = max(cfg.BETA_LOOKBACK_MONTHS, 60)

    fundamentals  = collector.get_current_fundamentals(tickers)
    hist_roe      = collector.get_historical_roe(tickers)
    prices        = collector.get_price_data(tickers, months=prices_months)
    kospi_prices  = collector.get_kospi_prices(months=prices_months)
    quality_fin   = collector.get_quality_financials(tickers)
    vkospi        = collector.get_vkospi()

    # ================================================================
    # 2. 가치 점수 (V_i)
    # ================================================================
    v_scorer = ValueScorer()
    v_result = v_scorer.calculate(
        universe=universe,
        fundamentals=fundamentals,
        hist_roe=hist_roe,
        prices=prices,
        kospi_prices=kospi_prices,
    )

    # ----------------------------------------------------------------
    # [소수 종목 보정] ValueScorer의 _normalize()는 10종목 미만에서 NaN을 반환.
    # 지정 종목 분석에서는 괴리율 원점수를 0~1 min-max 스케일링으로 대체합니다.
    # ----------------------------------------------------------------
    if v_result["V_score"].isna().all() and v_result["괴리율"].notna().any():
        print("  [보정] 소수 종목 모드: V_score를 괴리율 기반 min-max 정규화로 대체")
        gap = v_result["괴리율"].copy()
        gap_valid = gap.dropna()
        if len(gap_valid) >= 2:
            gap_min, gap_max = gap_valid.min(), gap_valid.max()
            if gap_max > gap_min:
                v_result["V_score"] = ((gap - gap_min) / (gap_max - gap_min)).round(4)
            else:
                v_result["V_score"] = 0.5  # 모두 동일한 괴리율
        elif len(gap_valid) == 1:
            v_result.loc[gap_valid.index, "V_score"] = 0.5  # 1종목이면 중립값

    # ================================================================
    # 3. 모멘텀 점수 (M_i)
    # ================================================================
    m_scorer = MomentumScorer()
    m_result = m_scorer.calculate(prices=prices, tickers=tickers)

    # ================================================================
    # 4. 품질 점수 (Q_i)
    # ================================================================
    q_scorer = QualityScorer()
    q_result = q_scorer.calculate(
        universe=universe,
        quality_fin=quality_fin,
        hist_roe=hist_roe,
    )

    # ================================================================
    # 5. 팩터 타이밍 점수 (T_i)
    # ================================================================
    t_scorer = FactorTimingScorer()
    t_result = t_scorer.calculate(
        prices=prices,
        fundamentals=fundamentals,
        universe=universe,
        kospi_prices=kospi_prices,
    )

    # ================================================================
    # 6. 결과 병합
    # ================================================================
    result = v_result.join(
        m_result[["Mom_12_1", "Mom_6_1", "Mom_3_1", "M_raw", "M_relative", "M_score"]],
        how="left",
    )
    result = result.join(
        q_result[["ROIC", "DROIC", "부채비율", "발생액비율", "FCF수익률", "이익안정성", "Q_score"]],
        how="left",
    )
    result = result.join(
        t_result[["beta_MKT", "beta_HML", "beta_SMB", "Mom_HML", "Mom_SMB", "T_raw", "T_score"]],
        how="left",
    )

    # ----------------------------------------------------------------
    # VKOSPI 기반 동적 가중치 선택
    # ----------------------------------------------------------------
    regime_weights = _get_regime_weights(vkospi)
    w_v = regime_weights["value"]
    w_m = regime_weights["momentum"]
    w_q = regime_weights["quality"]
    w_t = regime_weights["factor_timing"]

    print(f"\n[가중치 구간] VKOSPI={vkospi:.1f} -> {_regime_label(vkospi)}")
    print(f"  V={w_v:.2f}  M={w_m:.2f}  Q={w_q:.2f}  T={w_t:.2f}")

    # ----------------------------------------------------------------
    # 합산 점수 계산
    # ----------------------------------------------------------------
    all_scores = pd.DataFrame({
        "V": result["V_score"],
        "M": result["M_score"],
        "Q": result["Q_score"],
        "T": result["T_score"],
    })
    all_weights = np.array([w_v, w_m, w_q, w_t])
    vm_weights  = np.array([w_v, w_m])
    vmq_weights = np.array([w_v, w_m, w_q])

    def _wmean(scores_subset: pd.Series, weights: np.ndarray) -> float:
        """NaN 제외 가중 평균."""
        mask = scores_subset.notna().values
        if mask.sum() == 0:
            return np.nan
        w = weights[mask]
        v = scores_subset.values[mask].astype(float)
        return float((w * v).sum() / w.sum())

    result["VM_score"]   = all_scores[["V", "M"]].apply(
        lambda r: _wmean(r, vm_weights), axis=1
    ).round(4)
    result["VMQ_score"]  = all_scores[["V", "M", "Q"]].apply(
        lambda r: _wmean(r, vmq_weights), axis=1
    ).round(4)
    result["VMQT_score"] = all_scores[["V", "M", "Q", "T"]].apply(
        lambda r: _wmean(r, all_weights), axis=1
    ).round(4)

    # ================================================================
    # 7. 출력
    # ================================================================
    elapsed = time.time() - start_time
    print(f"\n총 소요 시간: {elapsed:.1f}초")

    sort_col_map = {
        "value": "V_score", "momentum": "M_score", "quality": "Q_score",
        "timing": "T_score", "vm": "VM_score", "vmq": "VMQ_score",
        "vmqt": "VMQT_score",
    }
    sort_col = sort_col_map[args.sort]
    ranked = result.dropna(subset=[sort_col]).sort_values(sort_col, ascending=False)

    print("\n" + "=" * 90)
    print(f"  [{args.sort.upper()} 기준] 지정 종목 분석 결과 ({len(ranked)}종목)"
          f"  (VKOSPI={vkospi:.1f}, {_regime_label(vkospi)} 구간)")
    print("=" * 90)

    OUTPUT_COLS = [
        "종목명", "섹터", "시가총액", "현재가",
        "V_score", "M_score", "Q_score", "T_score",
        "내재가치_RIM", "괴리율",
        "VMQT_score",
    ]
    output_cols = [c for c in OUTPUT_COLS if c in result.columns]

    pd.set_option("display.max_columns", len(output_cols) + 1)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    # 지정 종목 분석이므로 전체 출력 (head 제한 없음)
    print(ranked[output_cols].to_string())

    # ================================================================
    # 8. Excel 저장
    # ================================================================
    result_dir = Path("result")
    result_dir.mkdir(exist_ok=True)

    # 파일명에 종목 수 표기
    ticker_tag = "_".join(tickers_input[:3])
    if len(tickers_input) > 3:
        ticker_tag += f"_외{len(tickers_input)-3}"
    output_path = result_dir / f"score_custom_{ticker_tag}_{collector.base_date}.xlsx"
    (
        result[output_cols]
        .sort_values("VMQT_score", ascending=False, na_position="last")
        .to_excel(output_path, index_label="종목코드", engine="openpyxl")
    )
    print(f"\n스코어 결과 저장: {output_path}")

    # ================================================================
    # 9. 요약 통계
    # ================================================================
    _print_summary(result)

    # ================================================================
    # 10. EGARCH + GBM 몬테카를로 시뮬레이션
    # ================================================================
    if not args.no_sim:
        holding_days = _calc_holding_days(
            collector.base_date,
            args.sell_date,
            default=cfg.MC_DEFAULT_HOLDING_DAYS,
        )

        # λ̂ 추정
        lambda_est = LambdaEstimator(
            holding_days=holding_days,
            lookback_months=24,
        )
        lambda_result = lambda_est.estimate(
            prices=prices,
            universe=result,
            base_date=collector.base_date,
        )
        lambda_hat = lambda_result["lambda_hat"]

        # 지정 종목 전체가 시뮬레이션 대상
        sim_candidates = ranked.copy()

        # 현재가 컬럼 보장
        if "현재가" not in sim_candidates.columns and "종가" in universe.columns:
            sim_candidates["현재가"] = universe.loc[
                sim_candidates.index.intersection(universe.index), "종가"
            ]
        elif "현재가" not in sim_candidates.columns:
            latest_prices = prices.iloc[-1]
            sim_candidates["현재가"] = latest_prices.reindex(sim_candidates.index)

        # VMQT 스코어 보장
        if "VMQT_score" not in sim_candidates.columns:
            sim_candidates["VMQT_score"] = result.loc[
                sim_candidates.index, "VMQT_score"
            ]

        # MC 시뮬레이션 실행
        simulator = EGARCHSimulator(
            holding_days=holding_days,
            n_paths=args.sim_paths or cfg.MC_N_PATHS,
            lambda_hat=lambda_hat,
        )
        mc_result = simulator.run(
            prices=prices,
            candidates=sim_candidates,
            base_date=collector.base_date,
        )

        # Excel 저장 (mc_custom 접두사로 구별)
        if not mc_result.empty:
            simulator.save_to_excel(
                df=mc_result,
                base_date=collector.base_date,
                result_dir="result",
                filename_prefix=f"mc_custom_{ticker_tag}",
            )
    else:
        print("\n[--no-sim] MC 시뮬레이션을 건너뜁니다.")

    return result


# ================================================================
# 헬퍼 함수 (main.py와 동일)
# ================================================================
def _print_summary(result: pd.DataFrame) -> None:
    """팩터별 요약 통계 출력"""
    print("\n" + "=" * 60)
    print("  요약 통계")
    print("=" * 60)

    stats = {
        "V_score":    "가치 점수",
        "M_score":    "모멘텀 점수",
        "Q_score":    "품질 점수",
        "T_score":    "팩터타이밍 점수",
        "VM_score":   "V+M 합산",
        "VMQ_score":  "V+M+Q 합산",
        "VMQT_score": "V+M+Q+T 합산",
    }
    for col, label in stats.items():
        if col not in result.columns:
            continue
        s = result[col].dropna()
        if s.empty:
            print(f"{label:12s}: 유효 종목 없음")
            continue
        print(
            f"{label:12s}: 유효={len(s):3d}  "
            f"평균={s.mean():.4f}  중앙값={s.median():.4f}  "
            f"std={s.std():.4f}  "
            f"범위=[{s.min():.4f}, {s.max():.4f}]"
        )


def _calc_holding_days(base_date: str, sell_date: str | None, default: int = 63) -> int:
    """기준일~매도예정일 사이 영업일 수 계산."""
    if sell_date is None:
        return default
    try:
        base = datetime.strptime(base_date, "%Y%m%d").date()
        sell = datetime.strptime(sell_date, "%Y%m%d").date()
    except ValueError:
        print(f"[경고] sell_date 형식 오류 ({sell_date}). 기본값 {default}일 사용.")
        return default
    if sell <= base:
        print(f"[경고] sell_date({sell_date})가 base_date({base_date}) 이전입니다. 기본값 {default}일 사용.")
        return default
    days = int(np.busday_count(base, sell))
    days = max(days, 1)
    print(f"[보유기간] {base_date} → {sell_date}: {days} 영업일")
    return days


def _get_regime_weights(vkospi: float) -> dict:
    """VKOSPI 수준에 따른 팩터 가중치 선택"""
    if vkospi < cfg.VKOSPI_STABLE_THRESHOLD:
        return cfg.WEIGHTS_BY_REGIME["stable"]
    elif vkospi < cfg.VKOSPI_CRISIS_THRESHOLD:
        return cfg.WEIGHTS_BY_REGIME["caution"]
    else:
        return cfg.WEIGHTS_BY_REGIME["crisis"]


def _regime_label(vkospi: float) -> str:
    """VKOSPI 구간 레이블"""
    if vkospi < cfg.VKOSPI_STABLE_THRESHOLD:
        return "안정"
    elif vkospi < cfg.VKOSPI_CRISIS_THRESHOLD:
        return "경계"
    else:
        return "위기"


if __name__ == "__main__":
    result = main()
