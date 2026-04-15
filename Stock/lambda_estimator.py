"""
λ̂ (스코어 민감도) 백테스트 회귀추정 모듈

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
설계서 Step 3 — 드리프트(기대수익률) 설정
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

μi = Rf + λ̂ × Total_Score_i

λ̂ 추정 절차:
  ① 과거 매월 말 멀티팩터 모델을 소급 실행하여 전 종목의 Total Score 산출
  ② 각 종목의 이후 보유기간 실현 수익률(연율화)을 계산
  ③ 회귀분석 실행: R_realized = a + λ̂ × Score + ε
  ④ λ̂ 의 추정값과 유의성(t-값) 확인

※ 완전한 소급 실행에는 전체 팩터 스코어링 파이프라인의 과거 재실행이 필요하므로,
   본 모듈은 '과거 가격 데이터 + 간이 스코어(PBR 역수 기반 Value proxy)' 를
   활용한 간이 회귀 추정을 제공합니다.
   향후 과거 스코어 데이터가 축적되면 정밀 추정으로 전환할 수 있습니다.
"""

import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

try:
    import FinanceDataReader as fdr
    FDR_AVAILABLE = True
except ImportError:
    FDR_AVAILABLE = False

import config as cfg


class LambdaEstimator:
    """
    멀티팩터 스코어 민감도 λ̂ 를 백테스트 회귀분석으로 추정합니다.

    Parameters
    ----------
    holding_days : int
        보유기간 (영업일). 실현 수익률 산출에 사용.
    lookback_months : int
        백테스트 기간 (월). 과거 이 기간에 걸쳐 매월 말 스코어 → 실현수익률 쌍을 구성.
    rf_rate : float
        무위험 수익률 (연율화).
    """

    def __init__(
        self,
        holding_days: int = None,
        lookback_months: int = 24,
        rf_rate: float = None,
    ):
        self.holding_days = holding_days or cfg.MC_DEFAULT_HOLDING_DAYS
        self.lookback_months = lookback_months
        self.rf = rf_rate if rf_rate is not None else cfg.RF_RATE

    def estimate(
        self,
        prices: pd.DataFrame,
        universe: pd.DataFrame,
        base_date: str,
    ) -> dict:
        """
        λ̂ 를 추정합니다.

        Parameters
        ----------
        prices : pd.DataFrame
            일별 종가 DataFrame (index=date, columns=tickers).
        universe : pd.DataFrame
            유니버스 DataFrame (index=tickers, columns에 PBR 등 펀더멘탈 포함 가능).
        base_date : str
            현재 기준일 (YYYYMMDD).

        Returns
        -------
        dict
            {
                "lambda_hat": float,    # λ̂ 추정값
                "t_stat": float,        # t-통계량
                "p_value": float,       # p-value
                "r_squared": float,     # R²
                "n_observations": int,  # 관측치 수
                "intercept": float,     # 절편 (a)
                "is_significant": bool, # 5% 유의수준 유의 여부
                "method": str,          # 사용된 방법론
            }
        """
        print("\n===== λ̂ (스코어 민감도) 회귀 추정 =====")

        if prices.empty:
            print("  [경고] 가격 데이터 없음. 기본값 사용.")
            return self._default_result()

        # 매월 말 리밸런싱 일자 생성
        rebalance_dates = self._get_monthly_rebalance_dates(prices.index, base_date)
        if len(rebalance_dates) < 3:
            print(f"  [경고] 리밸런싱 일자 부족 ({len(rebalance_dates)}개). 기본값 사용.")
            return self._default_result()

        print(f"  리밸런싱 횟수: {len(rebalance_dates)}회 "
              f"({rebalance_dates[0].strftime('%Y-%m')} ~ {rebalance_dates[-1].strftime('%Y-%m')})")

        # 매 리밸런싱 시점에서 간이 스코어 → 실현 수익률 쌍 구성
        all_scores = []
        all_returns = []

        for reb_date in rebalance_dates:
            score_return_pairs = self._compute_score_return_pairs(
                prices, universe, reb_date
            )
            if score_return_pairs is not None:
                scores, returns = score_return_pairs
                all_scores.extend(scores)
                all_returns.extend(returns)

        if len(all_scores) < 30:
            print(f"  [경고] 관측치 부족 ({len(all_scores)}개 < 30). 기본값 사용.")
            return self._default_result()

        # 회귀분석: R_realized = a + λ̂ × Score + ε
        X = np.array(all_scores)
        Y = np.array(all_returns)

        # 이상치 제거 (수익률 ±200% 초과)
        valid_mask = np.abs(Y) < 2.0
        X = X[valid_mask]
        Y = Y[valid_mask]

        if len(X) < 30:
            print(f"  [경고] 이상치 제거 후 관측치 부족 ({len(X)}개). 기본값 사용.")
            return self._default_result()

        # OLS 회귀
        slope, intercept, r_value, p_value, std_err = sp_stats.linregress(X, Y)
        t_stat = slope / std_err if std_err > 0 else 0.0

        result = {
            "lambda_hat": float(slope),
            "t_stat": float(t_stat),
            "p_value": float(p_value),
            "r_squared": float(r_value ** 2),
            "n_observations": int(len(X)),
            "intercept": float(intercept),
            "is_significant": p_value < 0.05,
            "method": "간이 PBR-proxy 백테스트 회귀",
        }

        print(f"  λ̂ = {slope:.4f}  (t={t_stat:.2f}, p={p_value:.4f})")
        print(f"  R² = {r_value**2:.4f},  관측치 = {len(X)}개")
        print(f"  절편(a) = {intercept:.4f}")

        if result["is_significant"]:
            print(f"  ✓ 5% 유의수준에서 유의함")
        else:
            print(f"  ✗ 5% 유의수준에서 비유의 → 기본값({cfg.MC_LAMBDA_HAT_DEFAULT}) 권장")

        # λ̂ 가 음수이거나 비유의한 경우 기본값으로 대체
        if slope <= 0 or not result["is_significant"]:
            print(f"  → λ̂ 를 기본값 {cfg.MC_LAMBDA_HAT_DEFAULT}으로 대체합니다.")
            result["lambda_hat"] = cfg.MC_LAMBDA_HAT_DEFAULT

        return result

    def _compute_score_return_pairs(
        self,
        prices: pd.DataFrame,
        universe: pd.DataFrame,
        reb_date: pd.Timestamp,
    ) -> tuple | None:
        """
        특정 리밸런싱 일자에서 간이 스코어 → 보유기간 실현수익률 쌍 생성.

        간이 스코어: PBR 역수 기반 Value 프록시 + 모멘텀(과거 6개월 수익률)
        → 두 지표를 0~1 랭크 정규화 후 평균하여 종합 스코어 근사
        """
        # 리밸런싱 일자 ~ 보유기간 후 일자까지 가격 확인
        price_dates = prices.index.sort_values()
        reb_loc = price_dates.searchsorted(reb_date)

        if reb_loc >= len(price_dates):
            return None

        # 보유기간 후 인덱스
        end_loc = reb_loc + self.holding_days
        if end_loc >= len(price_dates):
            return None

        # 모멘텀 계산을 위한 과거 126일 (6개월) 확인
        mom_start_loc = reb_loc - 126
        if mom_start_loc < 0:
            return None

        reb_actual = price_dates[reb_loc]
        end_actual = price_dates[end_loc]
        mom_start = price_dates[mom_start_loc]

        # 리밸런싱 시점 가격 & 보유기간 종료 시점 가격
        p_reb = prices.loc[reb_actual].dropna()
        p_end = prices.loc[end_actual].dropna()
        p_mom_start = prices.loc[mom_start].dropna()

        # 공통 종목
        common = p_reb.index.intersection(p_end.index).intersection(p_mom_start.index)
        if len(common) < 20:
            return None

        # 실현 수익률 (보유기간, 연율화)
        raw_return = (p_end[common] / p_reb[common] - 1)
        annualized_return = raw_return * (252 / self.holding_days)

        # 간이 스코어: 모멘텀 (6개월 수익률)
        momentum = (p_reb[common] / p_mom_start[common] - 1)

        # 랭크 정규화 (0~1)
        mom_rank = momentum.rank(pct=True)

        # PBR 역수 (Value proxy) — universe에 PBR 있으면 사용
        if "PBR" in universe.columns:
            pbr = universe.reindex(common)["PBR"]
            pbr_valid = pbr.dropna()
            pbr_valid = pbr_valid[pbr_valid > 0]
            value_rank = (1.0 / pbr_valid).rank(pct=True)
            # 공통 종목만
            common_final = mom_rank.index.intersection(value_rank.index)
            if len(common_final) < 20:
                # PBR 없는 경우 모멘텀만 사용
                scores = mom_rank.dropna()
            else:
                scores = (mom_rank.reindex(common_final) * 0.5 +
                         value_rank.reindex(common_final) * 0.5)
        else:
            scores = mom_rank.dropna()

        # 공통 종목
        common_final = scores.index.intersection(annualized_return.index)
        if len(common_final) < 20:
            return None

        # 초과수익률 = 연율화 수익률 - Rf
        excess_return = annualized_return[common_final] - self.rf

        return scores[common_final].values.tolist(), excess_return.values.tolist()

    def _get_monthly_rebalance_dates(
        self,
        date_index: pd.DatetimeIndex,
        base_date: str,
    ) -> list:
        """과거 lookback_months 기간에서 매월 마지막 영업일 추출"""
        base_dt = pd.Timestamp(datetime.strptime(base_date, "%Y%m%d"))

        # 보유기간만큼의 여유 필요 (마지막 리밸런싱 후 보유기간 동안의 수익률 관측)
        last_reb = base_dt - pd.Timedelta(days=self.holding_days * 1.5)
        first_reb = base_dt - pd.Timedelta(days=self.lookback_months * 30)

        # 기간 내 거래일만 필터
        mask = (date_index >= first_reb) & (date_index <= last_reb)
        available = date_index[mask].sort_values()

        if available.empty:
            return []

        # 월별 마지막 영업일 추출
        monthly_last = available.to_series().groupby(
            available.to_period("M")
        ).last()

        return monthly_last.tolist()

    @staticmethod
    def _default_result() -> dict:
        """추정 실패 시 기본값 반환"""
        return {
            "lambda_hat": cfg.MC_LAMBDA_HAT_DEFAULT,
            "t_stat": 0.0,
            "p_value": 1.0,
            "r_squared": 0.0,
            "n_observations": 0,
            "intercept": 0.0,
            "is_significant": False,
            "method": "기본값 (추정 실패)",
        }
