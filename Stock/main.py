"""
멀티팩터 스코어링 모델 - V_i + M_i + Q_i + T_i 실행 스크립트
+ EGARCH+GBM 몬테카를로 시뮬레이션 (스코어 후속 파이프라인)

실행 방법:
    python main.py                    # 직전 영업일 기준
    python main.py --date 20260410    # 특정 날짜 기준
    python main.py --top 20           # 상위 N종목 출력
    python main.py --sort vmqt        # 정렬 기준 선택 (기본: vmqt)
    python main.py --sell-date 20260710  # 매도예정일 지정 (보유기간 결정)
    python main.py --no-sim           # MC 시뮬레이션 스킵 (스코어만)

VKOSPI 동적 가중치:
    VKOSPI < 20  (안정) : V=0.30 M=0.25 Q=0.30 T=0.15
    20 <= VKOSPI < 30 (경계) : V=0.30 M=0.15 Q=0.40 T=0.15
    VKOSPI >= 30 (위기) : V=0.30 M=0.05 Q=0.50 T=0.15
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Score 폴더를 패키지 경로에 추가 (value_score 등 Score/ 하위 모듈 탐색)
sys.path.insert(0, str(Path(__file__).parent / "Score"))

import config as cfg
from data_collector import DataCollector
from exit_signal import EGARCHSimulator
from lambda_estimator import LambdaEstimator
from factor_timing_score import FactorTimingScorer
from momentum_score import MomentumScorer
from quality_score import QualityScorer
from value_score import ValueScorer



def main():
    # ================================================================
    # 인자 파싱
    # ================================================================
    parser = argparse.ArgumentParser(description="멀티팩터 스코어링 + EGARCH MC 시뮬레이션")
    parser.add_argument("--date",      type=str, default=None, help="기준일 (YYYYMMDD)")
    parser.add_argument("--sell-date", type=str, default=None, help="매도 예정일 (YYYYMMDD). 미입력 시 기본 63 영업일")
    parser.add_argument("--top",       type=int, default=100,   help="상위 N종목 출력 (기본: 20)")
    parser.add_argument("--sim-paths", type=int, default=None, help="MC 시뮬레이션 경로 수 (기본: 10,000)")
    parser.add_argument("--no-sim",    action="store_true",    help="MC 시뮬레이션 스킵 (스코어만 산출)")
    parser.add_argument(
        "--sort",
        type=str,
        default="vmqt",
        choices=["value", "momentum", "quality", "timing", "vm", "vmq", "vmqt"],
        help="정렬 기준: value / momentum / quality / timing / vm / vmq / vmqt (기본)",
    )
    args = parser.parse_args()

    start_time = time.time()

    print("=" * 60)
    print("  멀티팩터 스코어링 모델 - V_i + M_i")
    print("=" * 60)

    # ================================================================
    # 1. 데이터 수집
    # ================================================================
    collector = DataCollector(base_date=args.date)

    universe      = collector.build_universe()
    tickers       = universe.index.tolist()
    fundamentals  = collector.get_current_fundamentals(tickers)
    hist_roe      = collector.get_historical_roe(tickers)
    prices        = collector.get_price_data(tickers)
    kospi_prices  = collector.get_kospi_prices()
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
    # 4. 팩터 타이밍 점수 (T_i)
    # ================================================================
    t_scorer = FactorTimingScorer()
    t_result = t_scorer.calculate(
        prices=prices,
        fundamentals=fundamentals,
        universe=universe,
        kospi_prices=kospi_prices,
    )

    # ================================================================
    # 5. 결과 병합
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
    # 합산 점수 계산 (NaN 제외 가중 평균 - 구현된 팩터만으로 자동 정규화)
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
        """NaN 제외 가중 평균. 유효 점수 없으면 NaN."""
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

    # 5-b: EGARCH+GBM MC 시뮬레이션은 스코어 출력 후 별도 실행 (아래 섹션 9)

    # ================================================================
    # 6. 출력
    # ================================================================
    elapsed = time.time() - start_time
    print(f"\n총 소요 시간: {elapsed:.1f}초")

    # 정렬 기준 선택
    sort_col_map = {
        "value":    "V_score",
        "momentum": "M_score",
        "quality":  "Q_score",
        "timing":   "T_score",
        "vm":       "VM_score",
        "vmq":      "VMQ_score",
        "vmqt":     "VMQT_score",
    }
    sort_col = sort_col_map[args.sort]
    ranked = result.dropna(subset=[sort_col]).sort_values(sort_col, ascending=False)

    print("\n" + "=" * 90)
    print(f"  [{args.sort.upper()} 기준] 상위 {args.top}종목  "
          f"(VKOSPI={vkospi:.1f}, {_regime_label(vkospi)} 구간)")
    print("=" * 90)

    # 출력 컬럼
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

    print(ranked.head(args.top)[output_cols].to_string())

    # ================================================================
    # 7. CSV 저장 (result/ 폴더) — 동일 컬럼 구조
    # ================================================================
    result_dir = Path("result")
    result_dir.mkdir(exist_ok=True)
    output_path = result_dir / f"score_result_{collector.base_date}.xlsx"
    (
        result[output_cols]
        .sort_values("VMQT_score", ascending=False, na_position="last")
        .to_excel(output_path, index_label="종목코드", engine="openpyxl")
    )
    print(f"\n전체 결과 저장: {output_path}")

    # ================================================================
    # 8. 요약 통계
    # ================================================================
    _print_summary(result)

    # ================================================================
    # 9. EGARCH + GBM 몬테카를로 시뮬레이션 (스코어 후속 파이프라인)
    # ================================================================
    if not args.no_sim:
        # 보유기간 결정
        holding_days = _calc_holding_days(
            collector.base_date,
            args.sell_date,
            default=cfg.MC_DEFAULT_HOLDING_DAYS,
        )

        # λ̂ 추정 (백테스트 회귀)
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

        # 상위 N종목 추출
        sim_candidates = ranked.head(args.top).copy()
        # 현재가 컬럼 보장
        if "현재가" not in sim_candidates.columns and "종가" in universe.columns:
            sim_candidates["현재가"] = universe.loc[
                sim_candidates.index.intersection(universe.index), "종가"
            ]
        elif "현재가" not in sim_candidates.columns:
            # prices에서 최신 종가 가져오기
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

        # Excel 저장 (result/ 폴더)
        if not mc_result.empty:
            simulator.save_to_excel(
                df=mc_result,
                base_date=collector.base_date,
                result_dir="result",
            )
    else:
        print("\n[--no-sim] MC 시뮬레이션을 건너뜁니다.")

    return result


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

    # 모멘텀 세부 통계
    if "Mom_12_1" in result.columns:
        print()
        print("[모멘텀 수익률 (%) 분포]")
        for col, label in [("Mom_12_1", "12-1"), ("Mom_6_1", "6-1"), ("Mom_3_1", "3-1")]:
            s = result[col].dropna()
            if not s.empty:
                print(
                    f"  Mom({label}): 평균={s.mean():.1f}%  "
                    f"중앙값={s.median():.1f}%  "
                    f"양수={( s > 0).sum()}종목 / 음수={(s < 0).sum()}종목"
                )

    # 가치 괴리율 분포
    if "괴리율" in result.columns:
        disc = result["괴리율"].dropna()
        if not disc.empty:
            print()
            print("[가치 괴리율 분포]")
            print(f"  저평가(괴리율 > 0): {(disc > 0).sum()}종목")
            print(f"  고평가(괴리율 < 0): {(disc < 0).sum()}종목")
            print(f"  평균 괴리율: {disc.mean():.1f}%")

    # 팩터 타이밍 세부 통계
    if "beta_HML" in result.columns:
        print()
        print("[팩터 타이밍 beta 분포]")
        for col, label in [("beta_HML", "beta_HML"), ("beta_SMB", "beta_SMB"), ("beta_MKT", "beta_MKT")]:
            s = result[col].dropna()
            if not s.empty:
                print(
                    f"  {label:10s}: 평균={s.mean():.3f}  "
                    f"std={s.std():.3f}  "
                    f"범위=[{s.min():.3f}, {s.max():.3f}]"
                )
        # 팩터 모멘텀 (유니버스 내 동일 값 - 첫 행에서 읽음)
        if "Mom_HML" in result.columns and result["Mom_HML"].notna().any():
            mom_hml = result["Mom_HML"].iloc[0]
            mom_smb = result["Mom_SMB"].iloc[0]
            print(f"  Mom(HML): {mom_hml:.2f}%   Mom(SMB): {mom_smb:.2f}%")


def _calc_holding_days(base_date: str, sell_date: str | None, default: int = 20) -> int:
    """기준일~매도예정일 사이 영업일 수 계산. sell_date 미입력 시 default 반환."""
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
