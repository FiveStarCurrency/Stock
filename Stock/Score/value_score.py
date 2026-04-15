"""
멀티팩터 스코어링 모델 - 가치 점수 (V_i) 계산 모듈

설계서 기준:
  V_i = 0.7 × Percentile(RIM 괴리율) + 0.3 × Percentile(PER/PBR 보조)

구성요소:
  1. ROE 추정 (Mean-Reversion 모델)
  2. 요구수익률 r (CAPM + 섹터 + Build-up 3중 평균)
  3. β 추정 (Vasicek Shrinkage)
  4. RIM 내재가치 + Terminal Value (Fade-Out)
  5. PER/PBR 섹터 내 백분위 보조지표
  6. Winsorize + Percentile Rank 정규화
"""

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg


class ValueScorer:
    """가치 점수 (V_i) 산출기"""

    def calculate(
        self,
        universe: pd.DataFrame,
        fundamentals: pd.DataFrame,
        hist_roe: pd.DataFrame,
        prices: pd.DataFrame,
        kospi_prices: pd.Series,
    ) -> pd.DataFrame:
        """
        유니버스 내 전체 종목의 가치 점수(V_i)를 산출합니다.

        Parameters
        ----------
        universe : pd.DataFrame
            build_universe()의 반환값 (index=ticker, 종목명/시가총액/섹터 등)
        fundamentals : pd.DataFrame
            현재 BPS, PER, PBR, EPS (index=ticker)
        hist_roe : pd.DataFrame
            과거 N년 ROE (index=ticker, columns=연도)
        prices : pd.DataFrame
            일별 종가 (index=date, columns=ticker)
        kospi_prices : pd.Series
            KOSPI 일별 종가

        Returns
        -------
        pd.DataFrame
            index=ticker, 가치 점수 관련 전체 컬럼 포함
        """
        tickers = universe.index.tolist()
        sectors = universe["섹터"]
        market_caps = universe["시가총액"]
        current_prices = universe["종가"]

        print("\n===== 가치 점수 (V_i) 산출 =====")

        # Step 1: β 추정
        print("[V-1] β 추정 중...")
        betas = self._calc_betas(prices, kospi_prices, tickers)

        # Step 2: 요구수익률 r
        print("[V-2] 요구수익률 산출 중...")
        req_returns = self._calc_required_returns(betas, market_caps, sectors)

        # Step 3: ROE 추정 (Mean-Reversion)
        print("[V-3] ROE 추정 중...")
        roe_est = self._estimate_roe(hist_roe, sectors)

        # Step 4: RIM 내재가치
        print("[V-4] RIM 내재가치 산출 중...")
        bps = fundamentals["BPS"].reindex(tickers)
        intrinsic = self._calc_rim_intrinsic(bps, roe_est, req_returns)

        # Step 5: RIM 괴리율
        v_main = (intrinsic - current_prices) / current_prices
        # 내재가치 산출 불가 종목은 NaN
        v_main = v_main.replace([np.inf, -np.inf], np.nan)

        # Step 6: PER/PBR 보조지표
        print("[V-5] PER/PBR 보조지표 산출 중...")
        per = fundamentals["PER"].reindex(tickers)
        pbr = fundamentals["PBR"].reindex(tickers)
        v_aux = self._calc_auxiliary(per, pbr, sectors)

        # Step 7: 정규화 및 합산
        print("[V-6] 정규화 및 최종 점수 산출 중...")
        v_main_norm = self._normalize(v_main)
        v_aux_norm = self._normalize(v_aux)

        v_score = cfg.V_MAIN_WEIGHT * v_main_norm + cfg.V_AUX_WEIGHT * v_aux_norm
        # NaN 처리: v_main이 NaN이면 v_aux만 사용
        mask_no_main = v_main_norm.isna() & v_aux_norm.notna()
        v_score[mask_no_main] = v_aux_norm[mask_no_main]

        # 결과 조합
        result = pd.DataFrame(
            {
                "종목명": universe["종목명"],
                "섹터": sectors,
                "시가총액": market_caps,
                "현재가": current_prices,
                "내재가치_RIM": intrinsic.round(0),
                "괴리율": (v_main * 100).round(2),
                "PER": per.round(2),
                "PBR": pbr.round(2),
                "Beta": betas.round(3),
                "요구수익률": (req_returns * 100).round(2),
                "ROE_추정": (roe_est * 100).round(2),
                "V_main": v_main_norm.round(4),
                "V_aux": v_aux_norm.round(4),
                "V_score": v_score.round(4),
            },
            index=tickers,
        )

        valid = result["V_score"].notna().sum()
        print(f"  가치 점수 산출 완료: {valid}/{len(tickers)}종목 유효")
        return result

    # ==========================================================
    # β 추정 (Vasicek Shrinkage)
    # ==========================================================
    def _calc_betas(
        self, prices: pd.DataFrame, kospi_prices: pd.Series, tickers: list
    ) -> pd.Series:
        """
        CAPM β를 추정하고 Vasicek Shrinkage를 적용합니다.

        β_adj = w × β_OLS + (1 - w) × 1.0
        w = n_obs / (n_obs + K)
        """
        market_ret = kospi_prices.pct_change().dropna()
        betas = pd.Series(np.nan, index=tickers)

        for ticker in tickers:
            if ticker not in prices.columns:
                continue

            stock_ret = prices[ticker].pct_change().dropna()

            # 날짜 정렬
            aligned = pd.concat(
                [stock_ret.rename("stock"), market_ret.rename("market")], axis=1
            ).dropna()

            n_obs = len(aligned)
            if n_obs < cfg.BETA_MIN_OBS:
                continue

            # OLS β
            cov_matrix = np.cov(aligned["stock"], aligned["market"])
            var_market = cov_matrix[1, 1]
            if var_market == 0:
                continue
            beta_ols = cov_matrix[0, 1] / var_market

            # Vasicek Shrinkage
            w = n_obs / (n_obs + cfg.VASICEK_SHRINKAGE_K)
            betas[ticker] = w * beta_ols + (1 - w) * 1.0

        # β 미추정 종목은 시장 β = 1.0으로 대체
        betas = betas.fillna(1.0)
        # 극단값 제한 (0 ~ 3)
        betas = betas.clip(0, 3)

        print(f"  β 추정 완료 - 평균: {betas.mean():.2f}, 범위: [{betas.min():.2f}, {betas.max():.2f}]")
        return betas

    # ==========================================================
    # 요구수익률 r (3중 평균)
    # ==========================================================
    def _calc_required_returns(
        self,
        betas: pd.Series,
        market_caps: pd.Series,
        sectors: pd.Series,
    ) -> pd.Series:
        """
        r = (r_CAPM + r_sector + r_buildup) / 3

        - r_CAPM  = Rf + β × ERP
        - r_sector = 동일 섹터 CAPM 평균
        - r_buildup = Rf + ERP + Size Premium (소형주)
        """
        rf = cfg.RF_RATE
        erp = cfg.ERP

        # 1) CAPM
        r_capm = rf + betas * erp

        # 2) 섹터 평균 CAPM
        sector_df = pd.DataFrame({"r_capm": r_capm, "sector": sectors})
        sector_mean = sector_df.groupby("sector")["r_capm"].transform("mean")
        r_sector = sector_mean

        # 3) Build-up (소형주 프리미엄)
        size_threshold = market_caps.quantile(cfg.SIZE_PREMIUM_THRESHOLD)
        size_prem = pd.Series(0.0, index=betas.index)
        size_prem[market_caps <= size_threshold] = cfg.SIZE_PREMIUM
        r_buildup = rf + erp + size_prem

        # 3중 평균
        r = (r_capm + r_sector + r_buildup) / 3

        # 최소값 제한 (음의 요구수익률 방지)
        r = r.clip(lower=rf)

        print(f"  요구수익률 - 평균: {r.mean()*100:.2f}%, 범위: [{r.min()*100:.2f}%, {r.max()*100:.2f}%]")
        return r

    # ==========================================================
    # ROE 추정 (Mean-Reversion)
    # ==========================================================
    def _estimate_roe(self, hist_roe: pd.DataFrame, sectors: pd.Series) -> pd.Series:
        """
        ROE_est = α × ROE_firm(중앙값) + (1 - α) × ROE_sector(중앙값)

        - ROE_firm: 과거 5년 ROE의 중앙값
        - ROE_sector: 동일 GICS 섹터 내 ROE 중앙값
        """
        alpha = cfg.ROE_BLEND_ALPHA

        # 기업별 ROE 중앙값
        roe_firm = hist_roe.median(axis=1)

        # 섹터별 ROE 중앙값
        sector_df = pd.DataFrame({"roe_firm": roe_firm, "sector": sectors})
        sector_median = sector_df.groupby("sector")["roe_firm"].transform("median")

        # Mean-Reversion 블렌딩
        roe_est = alpha * roe_firm + (1 - alpha) * sector_median

        # 데이터 없는 종목은 섹터 중앙값으로 대체
        mask_no_firm = roe_firm.isna() & sector_median.notna()
        roe_est[mask_no_firm] = sector_median[mask_no_firm]

        # 여전히 NaN인 경우 전체 유니버스 중앙값 사용
        overall_median = roe_firm.median()
        roe_est = roe_est.fillna(overall_median)

        print(f"  ROE 추정 - 평균: {roe_est.mean()*100:.2f}%, 중앙값: {roe_est.median()*100:.2f}%")
        return roe_est

    # ==========================================================
    # RIM 내재가치
    # ==========================================================
    def _calc_rim_intrinsic(
        self,
        bps: pd.Series,
        roe_est: pd.Series,
        req_returns: pd.Series,
    ) -> pd.Series:
        """
        P_intrinsic = BPS₀ + Σ(t=1→T) [(ROE_est - r) × BPS_(t-1)] / (1+r)^t + TV

        Terminal Value (Fade-Out):
          TV = [잔여이익_T × (1+g) / (r-g)] × fade_factor
        """
        T = cfg.RIM_FORECAST_YEARS
        g = cfg.LONG_TERM_GROWTH
        fade = cfg.FADE_FACTOR

        intrinsic = pd.Series(np.nan, index=bps.index)

        for ticker in bps.index:
            bps_0 = bps.get(ticker, np.nan)
            roe = roe_est.get(ticker, np.nan)
            r = req_returns.get(ticker, np.nan)

            # 유효성 검증
            if pd.isna(bps_0) or pd.isna(roe) or pd.isna(r):
                continue
            if bps_0 <= 0 or r <= g:
                continue

            # 명시적 추정 기간 (T년)
            residual_sum = 0.0
            bps_t = bps_0

            for t in range(1, T + 1):
                residual_income = (roe - r) * bps_t
                residual_sum += residual_income / ((1 + r) ** t)
                # BPS는 매년 ROE만큼 성장 (배당 미고려 단순화)
                bps_t = bps_t * (1 + roe)

            # Terminal Value (Fade-Out)
            residual_T = (roe - r) * bps_t
            if r > g and residual_T != 0:
                tv = residual_T * (1 + g) / (r - g) * fade
                tv_pv = tv / ((1 + r) ** T)
            else:
                tv_pv = 0.0

            intrinsic[ticker] = bps_0 + residual_sum + tv_pv

        # 내재가치가 음수인 경우 0으로 처리
        intrinsic = intrinsic.clip(lower=0)

        valid = intrinsic.notna().sum()
        print(f"  RIM 내재가치 - {valid}종목 산출 완료")
        return intrinsic

    # ==========================================================
    # PER/PBR 보조지표
    # ==========================================================
    def _calc_auxiliary(
        self,
        per: pd.Series,
        pbr: pd.Series,
        sectors: pd.Series,
    ) -> pd.Series:
        """
        V_aux = 0.5 × [1 - Percentile(PER, 섹터 내)] + 0.5 × [1 - Percentile(PBR, 섹터 내)]

        - 적자 기업(PER ≤ 0)은 PER 점수 0으로 처리
        - 섹터 내에서 PER/PBR이 낮을수록 높은 점수 (저평가 = 매력적)
        """
        v_aux = pd.Series(np.nan, index=per.index)
        combined = pd.DataFrame({"PER": per, "PBR": pbr, "sector": sectors})

        for sector, group in combined.groupby("sector"):
            if len(group) < 3:  # 섹터 내 종목이 너무 적으면 스킵
                continue

            # PER 점수: 적자(≤0) → 0, 양수 → 1 - Percentile
            per_scores = pd.Series(0.0, index=group.index)
            valid_per = group["PER"] > 0
            if valid_per.sum() > 1:
                ranks = group.loc[valid_per, "PER"].rank(pct=True)
                per_scores[valid_per] = 1 - ranks

            # PBR 점수: 양수만, 1 - Percentile
            pbr_scores = pd.Series(0.0, index=group.index)
            valid_pbr = group["PBR"] > 0
            if valid_pbr.sum() > 1:
                ranks = group.loc[valid_pbr, "PBR"].rank(pct=True)
                pbr_scores[valid_pbr] = 1 - ranks

            v_aux[group.index] = 0.5 * per_scores + 0.5 * pbr_scores

        return v_aux

    # ==========================================================
    # 정규화: Winsorize + Percentile Rank
    # ==========================================================
    def _normalize(self, scores: pd.Series) -> pd.Series:
        """
        Step 1: 양 끝 2.5% Winsorize
        Step 2: Percentile Rank (0~1)
        """
        s = scores.copy()
        valid = s.dropna()
        if len(valid) < 10:
            return s

        # Winsorize
        lower = valid.quantile(cfg.WINSORIZE_PCT)
        upper = valid.quantile(1 - cfg.WINSORIZE_PCT)
        s = s.clip(lower=lower, upper=upper)

        # Percentile Rank
        s = s.rank(pct=True)
        return s
