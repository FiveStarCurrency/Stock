"""
멀티팩터 스코어링 모델 - 품질 점수 (Q_i) 계산 모듈

설계서 기준:
  Q_i = 6개 서브 지표의 섹터 중립 퍼센타일 랭킹 가중 평균

서브 지표:
  1. ROIC          = 영업이익*(1-t) / (자기자본 + 이자부부채)
  2. DELTA_ROIC    = ROIC(당기) - ROIC(전기)
  3. 부채비율       = 총부채 / 자기자본                 [낮을수록 양호]
  4. 발생액비율     = (당기순이익 - 영업CF) / 총자산    [낮을수록 양호]
  5. FCF 수익률     = (영업CF - |CAPEX|) / 시가총액
  6. 이익안정성     = 1 / std(5년 ROE)

정규화 파이프라인:
  섹터 내 퍼센타일 랭킹 -> 6개 평균 -> Winsorize(2.5%) -> 전체 퍼센타일 랭크
"""

import numpy as np
import pandas as pd

import config as cfg


class QualityScorer:
    """품질 점수 (Q_i) 산출기"""

    # ================================================================
    # 메인 엔트리
    # ================================================================
    def calculate(
        self,
        universe: pd.DataFrame,
        quality_fin: pd.DataFrame,
        hist_roe: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        universe : pd.DataFrame
            index=ticker, columns 중 [섹터, 시가총액] 사용
        quality_fin : pd.DataFrame
            index=ticker, DataCollector.get_quality_financials() 반환값
        hist_roe : pd.DataFrame
            index=ticker, columns=연도(int) - 과거 ROE (이익안정성 proxy)

        Returns
        -------
        pd.DataFrame
            index=ticker
            columns=[ROIC, DROIC, 부채비율, 발생액비율, FCF수익률, 이익안정성,
                     Q_roic, Q_d_roic, Q_leverage, Q_accrual, Q_fcf, Q_stability,
                     Q_score]
        """
        print("\n===== 품질 점수 (Q_i) 산출 =====")
        tickers = universe.index.tolist()
        sectors = universe["섹터"].reindex(tickers)
        mktcap  = universe["시가총액"].reindex(tickers)
        fin     = quality_fin.reindex(tickers)
        t       = cfg.DEFAULT_TAX_RATE

        # -------- 1. ROIC --------
        print("[Q-1] ROIC 계산 중...")
        invested_capital = fin["equity"].fillna(0) + fin["interest_debt"].fillna(0)
        nopat = fin["operating_profit"] * (1 - t)
        roic = pd.Series(
            np.where(invested_capital > 0, nopat / invested_capital, np.nan),
            index=tickers,
        )

        # -------- 2. DELTA ROIC --------
        print("[Q-2] DELTA ROIC 계산 중...")
        prev_ic = fin["prev_equity"].fillna(0) + fin["prev_interest_debt"].fillna(0)
        prev_nopat = fin["prev_operating_profit"] * (1 - t)
        prev_roic = pd.Series(
            np.where(prev_ic > 0, prev_nopat / prev_ic, np.nan),
            index=tickers,
        )
        d_roic = roic - prev_roic

        # -------- 3. 부채비율 --------
        print("[Q-3] 부채비율 계산 중...")
        leverage = pd.Series(
            np.where(
                fin["equity"] > 0,
                fin["total_liabilities"] / fin["equity"],
                np.nan,
            ),
            index=tickers,
        )

        # -------- 4. 발생액비율 --------
        print("[Q-4] 발생액비율 계산 중...")
        # Sloan (1996): 순이익 - 영업CF / 총자산
        accrual = pd.Series(
            np.where(
                fin["total_assets"] > 0,
                (fin["net_income"] - fin["operating_cf"]) / fin["total_assets"],
                np.nan,
            ),
            index=tickers,
        )

        # -------- 5. FCF 수익률 --------
        print("[Q-5] FCF 수익률 계산 중...")
        # CAPEX는 현금흐름표에서 음수로 기재되는 경우가 많음 -> abs 처리
        capex_abs = fin["capex"].abs()
        fcf = fin["operating_cf"] - capex_abs
        fcf_yield = pd.Series(
            np.where(mktcap > 0, fcf / mktcap, np.nan),
            index=tickers,
        )

        # -------- 6. 이익안정성 --------
        print("[Q-6] 이익안정성 계산 중...")
        # 5년 ROE 표준편차의 역수: 변동성이 낮을수록 안정적
        roe_std = hist_roe.reindex(tickers).std(axis=1)
        stability = pd.Series(
            np.where(roe_std > 0, 1.0 / roe_std, np.nan),
            index=tickers,
        )

        # -------- 로우 지표 DataFrame --------
        df_raw = pd.DataFrame(
            {
                "ROIC":      roic * 100,      # % 단위로 표시
                "DROIC":     d_roic * 100,
                "부채비율":   leverage * 100,
                "발생액비율": accrual * 100,
                "FCF수익률":  fcf_yield * 100,
                "이익안정성": stability,
            }
        )

        # -------- 섹터 중립 퍼센타일 랭킹 --------
        print("[Q-7] 섹터 중립 정규화 중...")
        # 부채비율, 발생액비율은 낮을수록 양호 -> ascending=False (낮은 값이 높은 랭킹)
        REVERSE = {"부채비율", "발생액비율"}

        sub_scores = {}
        for col in df_raw.columns:
            ascending = col not in REVERSE
            sub_scores[f"Q_{col}"] = self._sector_neutral_rank(
                df_raw[col], sectors, ascending=ascending
            )

        sub_df = pd.DataFrame(sub_scores, index=tickers)

        # -------- Q_score: 서브 점수 가중 평균 --------
        weights = list(cfg.Q_SUB_WEIGHTS.values())  # 현재 동일 가중 (각 1/6)
        sub_cols = list(sub_df.columns)
        # 유효한 서브 점수만 이용한 가중 평균
        q_raw = sub_df[sub_cols].copy()
        w_arr = np.array(weights)

        def _weighted_mean_skipna(row: pd.Series) -> float:
            mask = row.notna().values
            if mask.sum() == 0:
                return np.nan
            w = w_arr[mask]
            v = row.values[mask].astype(float)
            return float((w * v).sum() / w.sum())

        q_score_raw = q_raw.apply(_weighted_mean_skipna, axis=1)

        # 최종 Winsorize + Percentile Rank
        q_score = self._normalize(q_score_raw).round(4)

        # -------- 결과 병합 --------
        result = pd.concat([df_raw, sub_df], axis=1)
        result["Q_score"] = q_score

        valid = result["Q_score"].notna().sum()
        print(f"  품질 점수 산출 완료: {valid}/{len(tickers)}종목 유효")
        self._print_sub_stats(sub_df)
        return result

    # ================================================================
    # 섹터 중립 퍼센타일 랭킹
    # ================================================================
    def _sector_neutral_rank(
        self,
        series: pd.Series,
        sectors: pd.Series,
        ascending: bool = True,
    ) -> pd.Series:
        """
        섹터 내에서 퍼센타일 랭킹(0~1)을 부여합니다.
        섹터 내 유효 종목이 cfg.Q_MIN_SECTOR_SIZE 미만이면
        해당 종목은 전체 유니버스 기준으로 랭킹합니다.

        Parameters
        ----------
        ascending : bool
            True  : 높은 값 -> 높은 랭킹 (ROIC, FCF 등)
            False : 낮은 값 -> 높은 랭킹 (부채비율, 발생액비율)
        """
        result = pd.Series(np.nan, index=series.index)
        min_size = cfg.Q_MIN_SECTOR_SIZE

        for sector, group in series.groupby(sectors):
            valid = group.dropna()
            if len(valid) < min_size:
                continue
            result.loc[valid.index] = valid.rank(pct=True, ascending=ascending)

        # 섹터 크기 부족 -> 전체 유니버스 기준 보완
        unranked = result.isna() & series.notna()
        if unranked.any():
            remaining = series[unranked]
            if len(remaining) >= 1:
                result.loc[remaining.index] = remaining.rank(pct=True, ascending=ascending)

        return result

    # ================================================================
    # 최종 정규화
    # ================================================================
    def _normalize(self, scores: pd.Series) -> pd.Series:
        """Winsorize(cfg.WINSORIZE_PCT) + Percentile Rank -> 0~1"""
        s = scores.copy()
        valid = s.dropna()

        if len(valid) < 10:
            return s

        lower = valid.quantile(cfg.WINSORIZE_PCT)
        upper = valid.quantile(1 - cfg.WINSORIZE_PCT)
        s = s.clip(lower=lower, upper=upper)
        s = s.rank(pct=True)
        return s

    # ================================================================
    # 요약 통계 출력
    # ================================================================
    @staticmethod
    def _print_sub_stats(sub_df: pd.DataFrame) -> None:
        """서브 지표별 유효 종목 수 출력"""
        print("\n  [서브 지표 유효 종목 수]")
        for col in sub_df.columns:
            n = sub_df[col].notna().sum()
            total = len(sub_df)
            print(f"    {col:15s}: {n}/{total}")
