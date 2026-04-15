"""
멀티팩터 스코어링 모델 - 모멘텀 점수 (M_i) 계산 모듈

설계서 기준:
  M_i_raw = 0.4 x Mom(12-1) + 0.3 x Mom(6-1) + 0.3 x Mom(3-1)
  M_i     = M_i_raw - Mean(M_j_raw)   [상대 모멘텀, 시장 방향성 제거]

모멘텀 정의 (영업일 기준):
  Mom(12-1) = (P_(t-21) - P_(t-252)) / P_(t-252)
  Mom(6-1)  = (P_(t-21) - P_(t-126)) / P_(t-126)
  Mom(3-1)  = (P_(t-21) - P_(t-63))  / P_(t-63)

  t     : 기준일 (가장 최근 영업일)
  t-21  : 단기 반전 효과(Short-Term Reversal) 제거를 위해 최근 1개월 skip
  t-N   : 각 룩백 시작점 (252 / 126 / 63 영업일)

최종 정규화: Winsorize(2.5%) -> Percentile Rank(0~1)
"""

import numpy as np
import pandas as pd

import config as cfg


class MomentumScorer:
    """모멘텀 점수 (M_i) 산출기"""

    # 영업일 기준 룩백 기간 레이블 -> 일수
    LOOKBACK: dict[str, int] = {
        "12-1": 252,   # 약 12개월
        "6-1":  126,   # 약  6개월
        "3-1":   63,   # 약  3개월
    }
    SKIP: int = 21     # 단기 반전 제거용 skip (약 1개월)

    # ================================================================
    # 메인 엔트리
    # ================================================================
    def calculate(
        self,
        prices: pd.DataFrame,
        tickers: list,
    ) -> pd.DataFrame:
        """
        유니버스 전체 종목의 모멘텀 점수(M_i)를 산출합니다.

        Parameters
        ----------
        prices : pd.DataFrame
            일별 종가 (index=date, columns=ticker)
            get_price_data() 의 반환값을 그대로 사용
        tickers : list
            유니버스 종목 코드 리스트

        Returns
        -------
        pd.DataFrame
            index=ticker
            columns=[Mom_12_1, Mom_6_1, Mom_3_1, M_raw, M_relative, M_score]
        """
        print("\n===== 모멘텀 점수 (M_i) 산출 =====")

        # Step 1: 룩백별 시그널 계산
        print("[M-1] 모멘텀 시그널 계산 중...")
        signals = self._calc_signals(prices, tickers)

        # Step 2: 3중 블렌딩 -> M_raw
        print("[M-2] 모멘텀 블렌딩 (0.4 / 0.3 / 0.3) 중...")
        m_raw = self._blend(signals, tickers)

        # Step 3: 상대 모멘텀 (유니버스 평균 차감) -> M_relative
        print("[M-3] 상대 모멘텀 변환 중...")
        m_relative = self._relative(m_raw)

        # Step 4: Winsorize + Percentile Rank -> M_score
        print("[M-4] 정규화 중...")
        m_score = self._normalize(m_relative)

        result = pd.DataFrame(
            {
                "Mom_12_1": signals["12-1"],
                "Mom_6_1":  signals["6-1"],
                "Mom_3_1":  signals["3-1"],
                "M_raw":       m_raw,
                "M_relative":  m_relative,
                "M_score":     m_score,
            }
        ).reindex(tickers)

        # 백분율 변환 (표시용)
        for col in ["Mom_12_1", "Mom_6_1", "Mom_3_1", "M_raw", "M_relative"]:
            result[col] = (result[col] * 100).round(2)

        valid = result["M_score"].notna().sum()
        print(f"  모멘텀 점수 산출 완료: {valid}/{len(tickers)}종목 유효")
        return result

    # ================================================================
    # Step 1: 개별 모멘텀 시그널
    # ================================================================
    def _calc_signals(
        self, prices: pd.DataFrame, tickers: list
    ) -> dict[str, pd.Series]:
        """
        3가지 룩백 기간의 모멘텀 시그널을 계산합니다.

        iloc 인덱스 규칙 (오름차순 날짜 정렬 기준):
          prices.iloc[-1]       = P_t   (최신)
          prices.iloc[-(k+1)]   = P_(t-k)

        예: P_(t-21)  = iloc[-22]
            P_(t-252) = iloc[-253]

        최소 데이터 요건: lookback + 1 개 이상의 유효 거래일
        """
        skip = self.SKIP
        signals: dict[str, pd.Series] = {}

        for label, lookback in self.LOOKBACK.items():
            min_obs = lookback + 1          # iloc[-(lookback+1)] 접근 최소 조건
            values: dict[str, float] = {}

            for ticker in tickers:
                if ticker not in prices.columns:
                    values[ticker] = np.nan
                    continue

                series = prices[ticker].dropna()

                if len(series) < min_obs:
                    values[ticker] = np.nan
                    continue

                p_recent = series.iloc[-(skip + 1)]      # P_(t-21): skip 이후 가격
                p_base   = series.iloc[-(lookback + 1)]  # P_(t-N) : 룩백 시작 가격

                if not np.isfinite(p_base) or p_base <= 0:
                    values[ticker] = np.nan
                    continue
                if not np.isfinite(p_recent):
                    values[ticker] = np.nan
                    continue

                values[ticker] = (p_recent - p_base) / p_base

            signals[label] = pd.Series(values, dtype=float)
            n_valid = signals[label].notna().sum()
            print(
                f"  Mom({label}): {n_valid}/{len(tickers)}종목 유효"
                f"  (최소 {min_obs}영업일 요구)"
            )

        return signals

    # ================================================================
    # Step 2: 3중 블렌딩
    # ================================================================
    def _blend(
        self,
        signals: dict[str, pd.Series],
        tickers: list,
    ) -> pd.Series:
        """
        M_raw = w_12 * Mom(12-1) + w_6 * Mom(6-1) + w_3 * Mom(3-1)

        가중치는 config.MOM_BLEND_WEIGHTS 에서 읽습니다.
        세 시그널 중 하나라도 NaN 이면 해당 종목은 M_raw = NaN.
        (skipna=False 로 엄격히 처리)
        """
        weights = cfg.MOM_BLEND_WEIGHTS  # {"12-1": 0.4, "6-1": 0.3, "3-1": 0.3}

        # 시그널 DataFrame 구성 후 가중합
        blend_df = pd.DataFrame(signals).reindex(tickers)
        weight_s  = pd.Series(weights)
        m_raw     = (blend_df * weight_s).sum(axis=1, skipna=False)

        n_valid = m_raw.notna().sum()
        print(
            f"  M_raw 유효: {n_valid}/{len(tickers)}종목 | "
            f"평균={m_raw.mean()*100:.2f}%,  "
            f"범위=[{m_raw.min()*100:.2f}%, {m_raw.max()*100:.2f}%]"
        )
        return m_raw

    # ================================================================
    # Step 3: 상대 모멘텀
    # ================================================================
    def _relative(self, m_raw: pd.Series) -> pd.Series:
        """
        M_relative = M_raw_i - Mean(M_raw, 유니버스)

        유니버스 전체의 평균 수익률을 차감하여 시장 방향성(베타)을 제거합니다.
        상승장에서는 모두 높은 모멘텀을 보이지만, 상대적으로 강한 종목이 점수를
        받는 구조입니다.

        NaN 종목은 평균 계산에서 제외(pandas 기본 동작)합니다.
        """
        universe_mean = m_raw.mean()   # skipna=True (기본값)
        m_relative    = m_raw - universe_mean

        print(
            f"  유니버스 M_raw 평균: {universe_mean*100:.2f}% 차감 | "
            f"M_relative 범위: [{m_relative.min()*100:.2f}%, {m_relative.max()*100:.2f}%]"
        )
        return m_relative

    # ================================================================
    # Step 4: 정규화 (Winsorize + Percentile Rank)
    # ================================================================
    def _normalize(self, scores: pd.Series) -> pd.Series:
        """
        Step 1: Winsorize  - 양 끝 cfg.WINSORIZE_PCT(2.5%) 절사
        Step 2: Percentile Rank - 0~1 로 변환

        가치 점수(ValueScorer)와 동일한 정규화 방법론 적용.
        """
        s     = scores.copy()
        valid = s.dropna()

        if len(valid) < 10:
            return s

        lower = valid.quantile(cfg.WINSORIZE_PCT)
        upper = valid.quantile(1 - cfg.WINSORIZE_PCT)
        s = s.clip(lower=lower, upper=upper)
        s = s.rank(pct=True)
        return s
