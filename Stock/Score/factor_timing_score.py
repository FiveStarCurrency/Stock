"""
멀티팩터 스코어링 모델 - 팩터 타이밍 점수 (T_i) 계산 모듈

설계서 기준:
  T_i = beta_i^HML x Mom(HML) + beta_i^SMB x Mom(SMB)

팩터 수익률 구성 (유니버스 내부 프록시):
  HML_proxy : 저PBR 하위 30% 평균 수익률 - 고PBR 상위 30% 평균 수익률
  SMB_proxy : 소형주 하위 30% 평균 수익률 - 대형주 상위 30% 평균 수익률

  * KRX 공식 스타일/규모 인덱스 대신 유니버스 내부 프록시 사용.
    현재 PBR/시가총액을 기준으로 포트폴리오를 고정한 후 과거 수익률을 소급하는
    근사 방식이므로, 36개월에 걸친 팩터 시계열을 별도 API 없이 구성할 수 있습니다.

FF3 회귀:
  R_i - Rf = alpha + beta_MKT x (R_m - Rf) + beta_HML x HML + beta_SMB x SMB + epsilon

  추정 기간: cfg.T_FF3_MIN_OBS 영업일 이상 (기본 250일)
  데이터 부족 종목: beta_MKT=1.0, beta_HML=0.0, beta_SMB=0.0 (중립 처리)

Vasicek Shrinkage:
  beta_HML_adj = w x beta_HML_OLS          (팩터 beta -> 0 수축)
  beta_SMB_adj = w x beta_SMB_OLS
  beta_MKT_adj = w x beta_MKT_OLS + (1-w) x 1.0  (시장 beta -> 1 수축)
  w = n_obs / (n_obs + K)

팩터 모멘텀:
  Mom(HML) = 최근 T_FACTOR_MOM_MONTHS 개월 HML 누적 수익률
  Mom(SMB) = 최근 T_FACTOR_MOM_MONTHS 개월 SMB 누적 수익률

극단값 제한:
  T_i_capped = clip(T_i_raw, -2sigma, +2sigma)

최종 정규화: Winsorize(2.5%) -> Percentile Rank (0~1)
"""

import numpy as np
import pandas as pd

import config as cfg


class FactorTimingScorer:
    """팩터 타이밍 점수 (T_i) 산출기"""

    FACTOR_QUANTILE: float = cfg.T_FACTOR_QUANTILE       # 상하위 30%
    FACTOR_MOM_DAYS: int   = cfg.T_FACTOR_MOM_MONTHS * 21  # ~126 영업일
    MIN_FACTOR_N:    int   = 5                             # 팩터 포트폴리오 최소 종목 수

    # ================================================================
    # 메인 엔트리
    # ================================================================
    def calculate(
        self,
        prices:       pd.DataFrame,  # index=date, cols=tickers (일별 종가)
        fundamentals: pd.DataFrame,  # index=tickers (BPS/EPS/PER/PBR)
        universe:     pd.DataFrame,  # index=tickers (시가총액/섹터)
        kospi_prices: pd.Series,     # KOSPI 일별 종가
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        prices       : DataCollector.get_price_data() 반환값
        fundamentals : DataCollector.get_current_fundamentals() 반환값
        universe     : DataCollector.build_universe() 반환값
        kospi_prices : DataCollector.get_kospi_prices() 반환값

        Returns
        -------
        pd.DataFrame
            index=tickers
            columns=[beta_MKT, beta_HML, beta_SMB,
                     Mom_HML(%), Mom_SMB(%),
                     T_raw, T_score]
        """
        print("\n===== 팩터 타이밍 점수 (T_i) 산출 =====")
        tickers = universe.index.tolist()

        # ---- Step 1: 팩터 수익률 시계열 구성 ----
        print("[T-1] HML/SMB 팩터 프록시 구성 중...")
        factors_df = self._build_factors(prices, fundamentals, universe, kospi_prices)

        if factors_df.empty or len(factors_df) < 30:
            print("  [경고] 팩터 수익률 데이터 부족 - T_score=0.5 (중립) 처리")
            result = pd.DataFrame(
                {
                    "beta_MKT": 1.0,
                    "beta_HML": 0.0,
                    "beta_SMB": 0.0,
                    "Mom_HML": 0.0,
                    "Mom_SMB": 0.0,
                    "T_raw": 0.0,
                    "T_score": 0.5,
                },
                index=tickers,
            )
            return result

        # ---- Step 2: 팩터 모멘텀 (6개월 누적 수익률) ----
        print("[T-2] 팩터 모멘텀 계산 중...")
        mom_hml = self._factor_momentum(factors_df["HML"])
        mom_smb = self._factor_momentum(factors_df["SMB"])
        print(f"  Mom(HML) = {mom_hml*100:.2f}%   Mom(SMB) = {mom_smb*100:.2f}%")

        # ---- Step 3: FF3 회귀 -> beta_HML, beta_SMB, beta_MKT ----
        print("[T-3] FF3 회귀 분석 중...")
        betas_df = self._run_ff3_regression(prices, factors_df, tickers)

        # ---- Step 4: T_raw ----
        print("[T-4] T_i 원시 점수 산출 중...")
        t_raw = betas_df["beta_HML"] * mom_hml + betas_df["beta_SMB"] * mom_smb

        # ---- Step 5: 극단값 제한 +-2sigma ----
        sigma = t_raw.std()
        if sigma > 0:
            t_capped = t_raw.clip(-2 * sigma, +2 * sigma)
        else:
            t_capped = t_raw.copy()

        # ---- Step 6: Winsorize + Percentile Rank ----
        print("[T-5] 정규화 중...")
        t_score = self._normalize(t_capped)

        # ---- 결과 조합 ----
        result = betas_df.copy()
        result["Mom_HML"] = round(mom_hml * 100, 4)   # % 단위, 유니버스 내 모든 종목 동일
        result["Mom_SMB"] = round(mom_smb * 100, 4)
        result["T_raw"]   = t_raw.round(4)
        result["T_score"] = t_score.round(4)

        valid = result["T_score"].notna().sum()
        print(f"  팩터 타이밍 점수 산출 완료: {valid}/{len(tickers)}종목 유효")
        return result

    # ================================================================
    # Step 1: HML / SMB 팩터 수익률 구성
    # ================================================================
    def _build_factors(
        self,
        prices:       pd.DataFrame,
        fundamentals: pd.DataFrame,
        universe:     pd.DataFrame,
        kospi_prices: pd.Series,
    ) -> pd.DataFrame:
        """
        유니버스 내부에서 HML/SMB 팩터 프록시를 구성합니다.

        HML (High Minus Low, 가치 팩터):
          - 가치주 : PBR 하위 FACTOR_QUANTILE 종목군 (저PBR = 싸다)
          - 성장주 : PBR 상위 FACTOR_QUANTILE 종목군 (고PBR = 비싸다)
          - HML(t) = equal-weight 수익률(가치주) - equal-weight 수익률(성장주)

        SMB (Small Minus Big, 규모 팩터):
          - 소형주 : 시가총액 하위 FACTOR_QUANTILE 종목군
          - 대형주 : 시가총액 상위 FACTOR_QUANTILE 종목군
          - SMB(t) = equal-weight 수익률(소형주) - equal-weight 수익률(대형주)

        MKT (시장 초과 수익률):
          - MKT(t) = KOSPI 수익률(t) - Rf/252

        Returns
        -------
        pd.DataFrame  index=date, columns=[MKT, HML, SMB]
        """
        rf_daily = cfg.RF_RATE / 252
        valid_tickers = [t for t in universe.index if t in prices.columns]
        if not valid_tickers:
            return pd.DataFrame()

        # 일별 수익률 행렬 (NaN 포함 유지 - 이후 mean(axis=1)이 skipna 처리)
        ret_matrix = prices[valid_tickers].pct_change()

        # ---------- HML 포트폴리오 ----------
        pbr = fundamentals["PBR"].reindex(valid_tickers).dropna()
        n_pbr = max(int(len(pbr) * self.FACTOR_QUANTILE), self.MIN_FACTOR_N)
        # 저PBR = 가치주 (싼 종목), 고PBR = 성장주 (비싼 종목)
        value_tickers  = pbr.nsmallest(n_pbr).index.tolist()
        growth_tickers = pbr.nlargest(n_pbr).index.tolist()

        # ---------- SMB 포트폴리오 ----------
        mktcap = universe["시가총액"].reindex(valid_tickers).dropna()
        n_mc = max(int(len(mktcap) * self.FACTOR_QUANTILE), self.MIN_FACTOR_N)
        small_tickers = mktcap.nsmallest(n_mc).index.tolist()
        large_tickers = mktcap.nlargest(n_mc).index.tolist()

        # 팩터 수익률 계산
        hml_ret = (
            self._portfolio_return(ret_matrix, value_tickers)
            - self._portfolio_return(ret_matrix, growth_tickers)
        )
        smb_ret = (
            self._portfolio_return(ret_matrix, small_tickers)
            - self._portfolio_return(ret_matrix, large_tickers)
        )

        # 시장 초과 수익률
        mkt_excess = kospi_prices.pct_change() - rf_daily

        # 날짜 정렬 및 결합
        factors = pd.concat(
            [
                mkt_excess.rename("MKT"),
                hml_ret.rename("HML"),
                smb_ret.rename("SMB"),
            ],
            axis=1,
        ).dropna()

        print(
            f"  HML: 가치주 {len(value_tickers)}종목 vs 성장주 {len(growth_tickers)}종목  "
            f"| 평균={hml_ret.mean()*100:.2f}%/일"
        )
        print(
            f"  SMB: 소형주 {len(small_tickers)}종목 vs 대형주 {len(large_tickers)}종목  "
            f"| 평균={smb_ret.mean()*100:.2f}%/일"
        )
        print(f"  팩터 수익률 기간: {len(factors)}거래일")
        return factors

    @staticmethod
    def _portfolio_return(ret_matrix: pd.DataFrame, tickers: list) -> pd.Series:
        """종목 리스트의 equal-weight 일별 수익률 계산 (NaN 종목 제외 평균)"""
        cols = [t for t in tickers if t in ret_matrix.columns]
        if not cols:
            return pd.Series(0.0, index=ret_matrix.index)
        return ret_matrix[cols].mean(axis=1)   # skipna=True (기본값)

    # ================================================================
    # Step 2: 팩터 모멘텀 (6개월 누적 수익률)
    # ================================================================
    def _factor_momentum(self, factor_ret: pd.Series) -> float:
        """
        최근 FACTOR_MOM_DAYS (약 6개월) 누적 수익률을 반환합니다.

        Returns
        -------
        float (소수, 예: 0.052 = +5.2%)
        """
        lookback = self.FACTOR_MOM_DAYS
        recent = factor_ret.iloc[-lookback:] if len(factor_ret) >= lookback else factor_ret
        return float((1 + recent).prod() - 1)

    # ================================================================
    # Step 3: FF3 회귀 + Vasicek Shrinkage
    # ================================================================
    def _run_ff3_regression(
        self,
        prices:     pd.DataFrame,
        factors_df: pd.DataFrame,   # columns=[MKT, HML, SMB]
        tickers:    list,
    ) -> pd.DataFrame:
        """
        각 종목에 대해 Fama-French 3-Factor 회귀를 수행합니다.

          R_i(t) - Rf = alpha + beta_MKT x MKT(t)
                              + beta_HML x HML(t)
                              + beta_SMB x SMB(t) + epsilon

        Vasicek Shrinkage:
          - 팩터 beta (HML, SMB) : 0 방향으로 수축
          - 시장 beta (MKT)      : 1 방향으로 수축
          - w = n_obs / (n_obs + K)

        데이터 부족 종목 (n < T_FF3_MIN_OBS):
          beta_MKT = 1.0, beta_HML = 0.0, beta_SMB = 0.0

        Returns
        -------
        pd.DataFrame  index=tickers, columns=[beta_MKT, beta_HML, beta_SMB]
        """
        rf_daily = cfg.RF_RATE / 252
        K        = cfg.VASICEK_SHRINKAGE_K
        min_obs  = cfg.T_FF3_MIN_OBS
        NEUTRAL  = {"beta_MKT": 1.0, "beta_HML": 0.0, "beta_SMB": 0.0}

        # 팩터 행렬 사전 구성 (date 인덱스 기준)
        factor_dates = factors_df.index
        X_factors    = factors_df[["MKT", "HML", "SMB"]].values   # (T, 3)

        records: dict[str, dict] = {}

        for ticker in tickers:
            if ticker not in prices.columns:
                records[ticker] = NEUTRAL.copy()
                continue

            # 초과 수익률 (팩터 날짜 기준 재색인)
            stock_excess = prices[ticker].pct_change().reindex(factor_dates) - rf_daily
            valid_mask   = stock_excess.notna().values
            n_obs        = int(valid_mask.sum())

            if n_obs < min_obs:
                records[ticker] = NEUTRAL.copy()
                continue

            y = stock_excess.values[valid_mask]          # (n,)
            X = np.column_stack([
                np.ones(n_obs),
                X_factors[valid_mask],                   # (n, 3)
            ])                                           # (n, 4)

            try:
                coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                _, beta_mkt_ols, beta_hml_ols, beta_smb_ols = coeffs

                # Vasicek Shrinkage
                w = n_obs / (n_obs + K)

                records[ticker] = {
                    "beta_MKT": float(w * beta_mkt_ols + (1 - w) * 1.0),  # -> 1
                    "beta_HML": float(w * beta_hml_ols),                   # -> 0
                    "beta_SMB": float(w * beta_smb_ols),                   # -> 0
                }
            except Exception:
                records[ticker] = NEUTRAL.copy()

        betas_df = pd.DataFrame.from_dict(records, orient="index")

        # 요약 출력
        valid_n = ((betas_df["beta_HML"] != 0.0) | (betas_df["beta_SMB"] != 0.0)).sum()
        print(
            f"  FF3 회귀 완료: {valid_n}/{len(tickers)}종목 유효 | "
            f"beta_HML 평균={betas_df['beta_HML'].mean():.3f}  "
            f"beta_SMB 평균={betas_df['beta_SMB'].mean():.3f}"
        )
        return betas_df

    # ================================================================
    # 정규화: Winsorize(2.5%) + Percentile Rank
    # ================================================================
    def _normalize(self, scores: pd.Series) -> pd.Series:
        """
        Step 1: Winsorize - 양 끝 cfg.WINSORIZE_PCT(2.5%) 절사
        Step 2: Percentile Rank - 0~1 변환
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
