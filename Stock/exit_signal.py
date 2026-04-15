"""
EGARCH + GBM 이중 몬테카를로 시뮬레이션
수익률 분포 추정 및 익절·손절 수준 설정 모듈

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
설계서 v1.0 — 8단계 프로세스 구현
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1  입력 파라미터 설정 (보유기간, 과거 데이터 범위)
Step 2  EGARCH(1,1) 변동성 모델링 (MLE)
Step 3  드리프트 μi = Rf + λ̂ × TotalScore  (멀티팩터 스코어 연동)
Step 4  이중 몬테카를로 시뮬레이션 (변동성 + 주가 경로 동시 생성)
Step 5  수익률 분포 구성 및 통계량 산출
Step 6  익절률·손절률 정의 (보수적 / 기본 / 공격적 3계층)
Step 7  투자 실행 조건 Go/No-Go + Kelly Criterion
Step 8  최종 출력 (콘솔 + Excel)

핵심:
  - 잔차 분포: N(0,1) 정규분포
  - 동일 z_t 를 변동성·주가 경로 양쪽에 사용 → 레버리지 효과 자기강화 반영
  - 보유기간 종료 시점의 최종 수익률로 분포 구성 (경로 min/max 아님)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import config as cfg

try:
    from arch import arch_model
    from arch.univariate import SkewStudent
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False


class EGARCHSimulator:
    """
    EGARCH + GBM 이중 몬테카를로 시뮬레이션 엔진

    멀티팩터 스코어링 모델의 후속 파이프라인으로,
    스코어가 높은 종목에 대해 수익률 분포를 확률적으로 추정하고
    익절/손절 수준, 최적 투자비중(Kelly), Go/No-Go 판정을 산출합니다.

    Parameters
    ----------
    holding_days : int
        보유기간 τ (영업일)
    n_paths : int
        몬테카를로 시뮬레이션 경로 수
    lambda_hat : float
        스코어 민감도 λ̂ (연율화 초과수익률 / 스코어 1단위)
    rf_rate : float
        무위험 수익률 (연율화, decimal)
    """

    def __init__(
        self,
        holding_days: int = None,
        n_paths: int = None,
        lambda_hat: float = None,
        rf_rate: float = None,
    ):
        self.tau = holding_days or cfg.MC_DEFAULT_HOLDING_DAYS
        self.N = n_paths or cfg.MC_N_PATHS
        self.lambda_hat = lambda_hat if lambda_hat is not None else cfg.MC_LAMBDA_HAT_DEFAULT
        self.rf = rf_rate if rf_rate is not None else cfg.RF_RATE

    # ================================================================
    # 메인 엔트리
    # ================================================================
    def run(
        self,
        prices: pd.DataFrame,
        candidates: pd.DataFrame,
        base_date: str,
    ) -> pd.DataFrame:
        """
        전체 8단계 프로세스 실행.

        Parameters
        ----------
        prices : pd.DataFrame
            일별 종가 (index=date, columns=tickers)
        candidates : pd.DataFrame
            시뮬레이션 대상 종목 (index=tickers)
            필수 컬럼: 종목명, 현재가 (또는 종가), VMQT_score
        base_date : str
            기준일 (YYYYMMDD)

        Returns
        -------
        pd.DataFrame
            종목별 시뮬레이션 결과 (Go/No-Go 포함)
        """
        if not ARCH_AVAILABLE:
            print("[오류] arch 패키지가 설치되지 않았습니다. pip install arch")
            return pd.DataFrame(index=candidates.index)

        tickers = candidates.index.tolist()
        n_data = self._calc_ndata(self.tau)

        print(f"\n{'='*70}")
        print(f"  EGARCH + GBM 이중 몬테카를로 시뮬레이션")
        print(f"{'='*70}")
        print(f"  보유기간 τ = {self.tau} 영업일")
        print(f"  과거 데이터 Ndata = {n_data} 영업일")
        print(f"  시뮬레이션 경로 = {self.N:,}개")
        print(f"  드리프트 λ̂ = {self.lambda_hat:.4f}")
        print(f"  무위험이자율 Rf = {self.rf:.4f}")
        print(f"  대상 종목 = {len(tickers)}개")
        print(f"{'='*70}")

        # Step 2: EGARCH 파라미터 추정
        print(f"\n[Step 2] EGARCH(1,1) 파라미터 추정 중...")
        egarch_params = self._fit_egarch_all(prices, tickers, n_data)

        # 종목별 시뮬레이션 + 분석
        records = {}
        for idx, ticker in enumerate(tickers):
            if (idx + 1) % 5 == 0 or idx == 0:
                print(f"\n[Step 4-7] 시뮬레이션 진행: {idx+1}/{len(tickers)}...")

            params = egarch_params.get(ticker)
            price_col = "현재가" if "현재가" in candidates.columns else "종가"
            current_price = float(candidates.at[ticker, price_col]) if price_col in candidates.columns else np.nan

            if params is None or pd.isna(current_price) or current_price <= 0:
                records[ticker] = self._empty_record(candidates, ticker)
                continue

            # Step 3: 드리프트
            vmqt = float(candidates.at[ticker, "VMQT_score"]) if (
                "VMQT_score" in candidates.columns and
                pd.notna(candidates.at[ticker, "VMQT_score"])
            ) else 0.5
            mu_daily = self._calc_drift(vmqt)
            mu_annual = self.rf + self.lambda_hat * vmqt

            # Step 4: 이중 MC 시뮬레이션
            terminal_returns = self._simulate(params, mu_daily, current_price)

            if terminal_returns is None:
                records[ticker] = self._empty_record(candidates, ticker)
                continue

            # Step 5: 분포 통계량
            dist_stats = self._compute_distribution_stats(terminal_returns)

            # Step 6: 익절/손절 수준
            exit_levels = self._calc_exit_levels(terminal_returns, dist_stats)

            # Step 7: Kelly + Go/No-Go
            kelly = self._kelly_criterion(dist_stats)
            go_decision, failed_reasons = self._go_nogo(dist_stats, kelly)

            # Step 8: 레코드 구성
            name = candidates.at[ticker, "종목명"] if "종목명" in candidates.columns else ticker
            records[ticker] = {
                "종목명": name,
                "Total_Score": round(vmqt, 4),
                "드리프트_μ(연율화)": f"{mu_annual*100:+.1f}%",
                "보유기간_τ": self.tau,
                # 분포 통계량
                "평균수익률_E[R]": round(dist_stats["E_R"] * 100, 2),
                "중앙값": round(dist_stats["median"] * 100, 2),
                "표준편차_σ": round(dist_stats["std_R"] * 100, 2),
                "왜도": round(dist_stats["skewness"], 3),
                "첨도": round(dist_stats["kurtosis"], 3),
                "승률_p": round(dist_stats["win_rate"] * 100, 1),
                # 기본 익절/손절 (조건부 기대값)
                "기대이익_G̅(%)": round(dist_stats["G_bar"] * 100, 2),
                "기대손실_L̅(%)": round(dist_stats["L_bar"] * 100, 2),
                # 계층적 수준
                "보수적_손절(%)": round(exit_levels["conservative"]["stop"] * 100, 2),
                "보수적_익절(%)": round(exit_levels["conservative"]["take"] * 100, 2),
                "공격적_손절_CVaR(%)": round(exit_levels["aggressive"]["stop"] * 100, 2),
                "공격적_익절_CTG(%)": round(exit_levels["aggressive"]["take"] * 100, 2),
                # 극단 통계
                "CTG_5%(%)": round(dist_stats["CTG"] * 100, 2),
                "CVaR_5%(%)": round(dist_stats["CVaR"] * 100, 2),
                "VaR_5%(%)": round(dist_stats["VaR_5"] * 100, 2),
                # 손익비 & Kelly
                "손익비_GPR": round(dist_stats["GPR"], 2),
                "Kelly_f*": round(kelly["kelly_full"] * 100, 2),
                "Half_Kelly(%)": round(kelly["kelly_half"] * 100, 2),
                # 판정
                "Go_NoGo": "Go ✓" if go_decision else "No-Go ✗",
                "미충족조건": ", ".join(failed_reasons) if failed_reasons else "-",
                # EGARCH 및 비대칭 정보
                "EGARCH_γ(레버리지)": round(params["gamma_lev"], 4),
                "EGARCH_β(지속성)": round(params["beta"], 4),
                "t_비대칭(λ)": round(params.get("lambda_skew", 0.0), 4),
                "t_자유도(η)": round(params.get("eta", 8.0), 2),
                "폴백여부": "Y" if params["fallback"] else "N",
            }

        result_df = pd.DataFrame.from_dict(records, orient="index")
        result_df.index.name = "종목코드"

        # 콘솔 출력
        self._print_results(result_df)

        return result_df

    # ================================================================
    # Step 1: 입력 파라미터
    # ================================================================
    @staticmethod
    def _calc_ndata(tau: int) -> int:
        """보유기간 기반 과거 데이터 길이 결정 (5배 규칙 + 하한/상한)"""
        return max(cfg.MC_DATA_MIN, min(cfg.MC_DATA_MULTIPLIER * tau, cfg.MC_DATA_MAX))

    # ================================================================
    # Step 2: EGARCH(1,1) 추정
    # ================================================================
    def _fit_egarch_all(
        self,
        prices: pd.DataFrame,
        tickers: list,
        n_data: int,
    ) -> dict:
        """
        전 종목에 대해 EGARCH(1,1) 파라미터를 MLE로 추정합니다.

        Returns
        -------
        dict {ticker: {omega, alpha, gamma_lev, beta, sigma_last, n_obs, fallback}}
        """
        results = {}
        n_ok = n_fb = 0

        for i, ticker in enumerate(tickers):
            if (i + 1) % 10 == 0:
                print(f"  EGARCH 추정: {i+1}/{len(tickers)} "
                      f"(성공 {n_ok} / 폴백 {n_fb})")

            if ticker not in prices.columns:
                results[ticker] = None
                n_fb += 1
                continue

            # Ndata 만큼만 사용
            price_series = prices[ticker].dropna()
            if len(price_series) > n_data:
                price_series = price_series.iloc[-n_data:]

            ret = price_series.pct_change().dropna() * 100  # % 단위

            if len(ret) < 100:
                results[ticker] = self._fallback_params(ret)
                n_fb += 1
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # 방안 5: 비대칭 팻테일 Skewed-t 사용
                    mdl = arch_model(
                        ret, vol="EGARCH", p=1, o=1, q=1,
                        dist="skewstudent", mean="Zero",
                    )
                    res = mdl.fit(disp="off", show_warning=False)

                p = res.params
                omega     = float(p.get("omega",    p.get("Omega",    0.0)))
                alpha     = float(p.get("alpha[1]", p.get("Alpha[1]", 0.1)))
                gamma_lev = float(p.get("gamma[1]", p.get("Gamma[1]", 0.0)))
                beta      = float(p.get("beta[1]",  p.get("Beta[1]",  0.9)))
                eta       = float(p.get("eta",      p.get("nu",       8.0)))
                lambda_sk = float(p.get("lambda",   0.0))
                sigma_last = float(res.conditional_volatility.iloc[-1])

                if not np.isfinite(sigma_last) or sigma_last <= 0:
                    raise ValueError("invalid sigma")

                results[ticker] = {
                    "omega": omega, "alpha": alpha,
                    "gamma_lev": gamma_lev, "beta": beta,
                    "eta": eta, "lambda_skew": lambda_sk,
                    "sigma_last": sigma_last,
                    "n_obs": len(ret), "fallback": False,
                }
                n_ok += 1

            except Exception:
                results[ticker] = self._fallback_params(ret)
                n_fb += 1

        print(f"  EGARCH 추정 완료: {n_ok}건 성공 / {n_fb}건 폴백(역사적 변동성)")
        return results

    @staticmethod
    def _fallback_params(ret: pd.Series) -> dict | None:
        """추정 실패 시 상수 변동성 폴백"""
        if len(ret) < 10:
            return None
        sigma = float(ret.std())
        var = sigma ** 2
        omega = np.log(var) if var > 0 else 0.0
        return {
            "omega": omega, "alpha": 0.0,
            "gamma_lev": 0.0, "beta": 0.0,
            "eta": 8.0, "lambda_skew": 0.0,
            "sigma_last": sigma,
            "n_obs": len(ret), "fallback": True,
        }

    # ================================================================
    # Step 3: 드리프트
    # ================================================================
    def _calc_drift(self, total_score: float) -> float:
        """멀티팩터 스코어 연동 일별 드리프트 (연율화 → 일별)"""
        mu_annual = self.rf + self.lambda_hat * total_score
        return mu_annual / 252.0

    # ================================================================
    # Step 4: 이중 몬테카를로 시뮬레이션
    # ================================================================
    def _simulate(
        self,
        params: dict,
        mu_daily: float,
        current_price: float,
    ) -> np.ndarray | None:
        """
        EGARCH + GBM 이중 시뮬레이션으로 보유기간 종료 시점 수익률 분포 생성.

        핵심: 동일한 z_t가 변동성 경로와 주가 경로에 동시 사용됩니다.
        이를 통해 레버리지 효과(주가 하락 → 변동성 상승 → 추가 하락)의
        자기강화 메커니즘이 자연스럽게 반영됩니다.

        Returns
        -------
        np.ndarray  shape: (N,)  — 보유기간 수익률 R = S_final / S_0 - 1
        """
        omega     = params["omega"]
        alpha     = params["alpha"]
        gamma_lev = params["gamma_lev"]
        beta      = params["beta"]
        eta       = params["eta"]
        lambda_sk = params["lambda_skew"]
        sigma0    = params["sigma_last"]   # % 단위

        N = self.N
        E_abs_z = np.sqrt(2.0 / np.pi)    # N(0,1) 기준 E[|z|]. EGARCH 분산 갱신 근사용.

        # 초기 상태
        log_var = np.full(N, np.log(sigma0 ** 2))     # ln(σ²), % 기준
        S = np.full(N, current_price, dtype=np.float64)
        z_prev = np.zeros(N)

        # 안전장치: log_var 범위
        LOG_VAR_MAX = np.log(50.0 ** 2)   # 일별 최대 변동성 50%
        LOG_VAR_MIN = np.log(0.01 ** 2)   # 일별 최소 변동성 0.01%
        
        # 점프 확산 파라미터 (방안 5)
        dt = cfg.MC_DELTA_T
        lam_j = cfg.MC_JUMP_LAMBDA
        mu_j = cfg.MC_JUMP_MU
        sig_j = cfg.MC_JUMP_SIGMA
        
        # 기댓값 보정 (Compensator)
        # lam_j * (exp(mu_j + 0.5*sig_j^2) - 1) 은 연간 점프의 기댓값
        compensator_annual = lam_j * (np.exp(mu_j + 0.5 * sig_j**2) - 1.0)
        compensator_daily = compensator_annual * dt

        for _ in range(self.tau):
            # log_var 클리핑
            log_var = np.clip(log_var, LOG_VAR_MIN, LOG_VAR_MAX)
            sigma_pct = np.exp(0.5 * log_var)          # % 단위
            sigma_dec = sigma_pct / 100.0              # 일별 변동성 (decimal)

            # (a) 방안 5: 비대칭 팻테일 (Skewed-t) 샘플링
            if ARCH_AVAILABLE:
                skewt_sim = SkewStudent().simulate([eta, lambda_sk])
                z_t = skewt_sim(N)
            else:
                z_t = np.random.standard_normal(N)

            # (b) EGARCH 분산 갱신
            log_var = (omega
                       + alpha * (np.abs(z_t) - E_abs_z)
                       + gamma_lev * z_t
                       + beta * log_var)

            # (c) 방안 5: Jump-Diffusion 결합 주가 경로
            n_jumps = np.random.poisson(lam_j * dt, N)
            jump_size = np.random.normal(mu_j, sig_j, N)
            
            # [버그 수정]: sigma_dec는 이미 일별 변동성이므로 np.sqrt(dt)를 곱하지 않음 (1일 단위 진행)
            log_ret = (mu_daily - compensator_daily - 0.5 * sigma_dec ** 2) \
                      + sigma_dec * z_t \
                      + n_jumps * jump_size
                      
            S = S * np.exp(np.clip(log_ret, -0.5, 0.5))  # 1일 ±50% 클리핑

            z_prev = z_t

        # 보유기간 종료 시점 수익률
        terminal_returns = S / current_price - 1.0     # shape: (N,)

        # 유효한 경로만 필터링
        valid = terminal_returns[np.isfinite(terminal_returns)]
        if len(valid) < 100:
            return None

        return valid

    # ================================================================
    # Step 5: 수익률 분포 통계량
    # ================================================================
    @staticmethod
    def _compute_distribution_stats(returns: np.ndarray) -> dict:
        """
        10,000개 수익률로부터 분포 통계량을 산출합니다.

        Returns
        -------
        dict with keys:
            E_R, median, std_R, skewness, kurtosis,
            win_rate, lose_rate, G_bar, L_bar,
            CTG, CVaR, VaR_5, GPR
        """
        # 기본 통계
        E_R = float(np.mean(returns))
        median = float(np.median(returns))
        std_R = float(np.std(returns, ddof=1))
        skewness = float(sp_stats.skew(returns))
        kurtosis = float(sp_stats.kurtosis(returns))

        # 분포 분해 (기준: 0, 원금 보전)
        wins = returns[returns >= 0]
        losses = returns[returns < 0]

        win_rate = len(wins) / len(returns) if len(returns) > 0 else 0.0
        lose_rate = 1.0 - win_rate

        G_bar = float(np.mean(wins)) if len(wins) > 0 else 0.0       # 조건부 기대이익
        L_bar = float(np.mean(np.abs(losses))) if len(losses) > 0 else 0.0  # 조건부 기대손실

        # 극단 통계
        Q5 = float(np.percentile(returns, 5))
        Q95 = float(np.percentile(returns, 95))

        tail_low = returns[returns <= Q5]
        tail_high = returns[returns >= Q95]

        CTG = float(np.mean(tail_high)) if len(tail_high) > 0 else 0.0         # 상위 5% 평균
        CVaR = float(np.mean(np.abs(tail_low))) if len(tail_low) > 0 else 0.0  # 하위 5% 평균 손실

        GPR = G_bar / L_bar if L_bar > 0 else float("inf")   # 손익비

        return {
            "E_R": E_R,
            "median": median,
            "std_R": std_R,
            "skewness": skewness,
            "kurtosis": kurtosis,
            "win_rate": win_rate,
            "lose_rate": lose_rate,
            "G_bar": G_bar,
            "L_bar": L_bar,
            "CTG": CTG,
            "CVaR": CVaR,
            "VaR_5": Q5,
            "GPR": GPR,
        }

    # ================================================================
    # Step 6: 익절/손절 수준 정의
    # ================================================================
    @staticmethod
    def _calc_exit_levels(returns: np.ndarray, stats: dict) -> dict:
        """
        계층적 손절/익절 수준 산출.

        | 수준      | 손절 기준         | 익절 기준         |
        |-----------|-------------------|-------------------|
        | 보수적    | Q25               | Q75               |
        | 기본(권장) | L̅ (조건부 기대손실) | G̅ (조건부 기대이익) |
        | 공격적    | CVaR5%            | CTG5%             |
        """
        Q25 = float(np.percentile(returns, cfg.MC_CONSERVATIVE_Q_LOW * 100))
        Q75 = float(np.percentile(returns, cfg.MC_CONSERVATIVE_Q_HIGH * 100))

        return {
            "conservative": {
                "stop": Q25,         # 보수적 손절
                "take": Q75,         # 보수적 익절
            },
            "standard": {
                "stop": -stats["L_bar"],    # 기본 손절 (음수로 변환)
                "take": stats["G_bar"],     # 기본 익절
            },
            "aggressive": {
                "stop": -stats["CVaR"],     # 공격적 손절 (극단까지 인내)
                "take": stats["CTG"],       # 공격적 익절
            },
        }

    # ================================================================
    # Step 7: Kelly Criterion + Go/No-Go
    # ================================================================
    @staticmethod
    def _kelly_criterion(stats: dict) -> dict:
        """
        Kelly Criterion — 최적 투자 비중 산출.

        f* = E[R] / Var(R)
        f_practical = f* / 2  (Half Kelly, 실무 권장)
        """
        E_R = stats["E_R"]
        var_R = stats["std_R"] ** 2

        if var_R <= 0:
            f_star = 0.0
        else:
            f_star = E_R / var_R

        # 실무적 상한 (최대 100%)
        f_star = min(max(f_star, 0.0), 1.0)

        return {
            "kelly_full": f_star,
            "kelly_half": f_star / 2.0,
        }

    @staticmethod
    def _go_nogo(stats: dict, kelly: dict) -> tuple:
        """
        투자 실행 조건 판정 (4개 조건 동시 충족).

        조건 1: E[R] > 0       — 기대값 양수
        조건 2: p > 0.50       — 승률 50% 초과
        조건 3: GPR > 1.5      — 손익비 1.5배 초과
        조건 4: f* > 0.05      — 켈리 비중 5% 초과

        Returns
        -------
        (bool, list[str])
            go_decision, failed_reasons
        """
        conditions = {
            "E[R]>0": stats["E_R"] > cfg.MC_GO_MIN_EXPECTED_RETURN,
            "승률>50%": stats["win_rate"] > cfg.MC_GO_MIN_WIN_RATE,
            "GPR>1.5": stats["GPR"] > cfg.MC_GO_MIN_GPR,
            "Kelly>5%": kelly["kelly_full"] > cfg.MC_GO_MIN_KELLY,
        }

        failed = [name for name, passed in conditions.items() if not passed]
        return len(failed) == 0, failed

    # ================================================================
    # Step 8: 콘솔 출력
    # ================================================================
    @staticmethod
    def _print_results(df: pd.DataFrame) -> None:
        """종목별 시뮬레이션 결과를 콘솔에 출력합니다."""
        if df.empty:
            print("\n[결과] 시뮬레이션 결과 없음")
            return

        print(f"\n{'='*90}")
        print(f"  EGARCH + GBM 몬테카를로 시뮬레이션 결과")
        print(f"{'='*90}")

        # Go 종목과 No-Go 종목 분리
        go_mask = df["Go_NoGo"].str.contains("Go ✓", na=False)
        go_df = df[go_mask]
        nogo_df = df[~go_mask]

        if not go_df.empty:
            print(f"\n{'─'*60}")
            print(f"  ✓ Go 종목 ({len(go_df)}개) — 투자 실행 가능")
            print(f"{'─'*60}")
            display_cols = [
                "종목명", "Total_Score", "승률_p",
                "기대이익_G̅(%)", "기대손실_L̅(%)",
                "손익비_GPR", "Half_Kelly(%)", "Go_NoGo",
            ]
            valid_cols = [c for c in display_cols if c in go_df.columns]
            print(go_df[valid_cols].to_string())

            # 해석 출력
            print(f"\n  [해석]")
            for ticker, row in go_df.iterrows():
                name = row.get("종목명", ticker)
                tau = row.get("보유기간_τ", "?")
                p = row.get("승률_p", 0)
                g = row.get("기대이익_G̅(%)", 0)
                l = row.get("기대손실_L̅(%)", 0)
                cvar = row.get("CVaR_5%(%)", 0)
                gpr = row.get("손익비_GPR", 0)
                hk = row.get("Half_Kelly(%)", 0)
                print(f"  • {name}({ticker}): {tau}일 보유 시, "
                      f"약 {p:.0f}% 확률로 이익 (평균 +{g:.1f}%), "
                      f"손실 시 평균 −{l:.1f}%. "
                      f"극단하락(5%) 시 −{cvar:.1f}%. "
                      f"손익비 {gpr:.2f}, 투자비중 {hk:.1f}% 권장")

        if not nogo_df.empty:
            print(f"\n{'─'*60}")
            print(f"  ✗ No-Go 종목 ({len(nogo_df)}개) — 투자 미권장")
            print(f"{'─'*60}")
            display_cols = [
                "종목명", "Total_Score", "평균수익률_E[R]",
                "승률_p", "손익비_GPR", "미충족조건",
            ]
            valid_cols = [c for c in display_cols if c in nogo_df.columns]
            print(nogo_df[valid_cols].to_string())

        print(f"\n{'='*90}")

    # ================================================================
    # Excel 저장
    # ================================================================
    def save_to_excel(
        self,
        df: pd.DataFrame,
        base_date: str,
        result_dir: str = "result",
        filename_prefix: str = "mc_simulation",
    ) -> Path:
        """
        시뮬레이션 결과를 Excel 파일로 저장합니다.

        Parameters
        ----------
        df : pd.DataFrame
            시뮬레이션 결과 DataFrame
        base_date : str
            기준일 (YYYYMMDD)
        result_dir : str
            저장 디렉터리
        filename_prefix : str
            파일명 접두사 (기본: 'mc_simulation', 커스텀: 'mc_custom_...' 등)

        Returns
        -------
        Path
            저장된 파일 경로
        """
        out_dir = Path(result_dir)
        out_dir.mkdir(exist_ok=True)

        filename = f"{filename_prefix}_{base_date}.xlsx"
        filepath = out_dir / filename

        try:
            with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
                # 시트 1: 전체 결과
                df.to_excel(writer, sheet_name="시뮬레이션결과", index_label="종목코드")

                # 시트 2: Go 종목만
                go_mask = df["Go_NoGo"].str.contains("Go ✓", na=False)
                go_df = df[go_mask]
                if not go_df.empty:
                    go_df.to_excel(writer, sheet_name="Go종목", index_label="종목코드")

                # 시트 3: 투자 요약 — 파라미터 정보
                summary_data = {
                    "파라미터": [
                        "보유기간 τ (영업일)",
                        "시뮬레이션 경로 수",
                        "λ̂ (스코어 민감도)",
                        "무위험이자율 Rf",
                        "Go 조건: E[R] >",
                        "Go 조건: 승률 >",
                        "Go 조건: GPR >",
                        "Go 조건: Kelly f* >",
                        "분석 대상 종목 수",
                        "Go 종목 수",
                        "No-Go 종목 수",
                    ],
                    "값": [
                        self.tau,
                        self.N,
                        self.lambda_hat,
                        self.rf,
                        cfg.MC_GO_MIN_EXPECTED_RETURN,
                        cfg.MC_GO_MIN_WIN_RATE,
                        cfg.MC_GO_MIN_GPR,
                        cfg.MC_GO_MIN_KELLY,
                        len(df),
                        go_mask.sum(),
                        (~go_mask).sum(),
                    ],
                }
                pd.DataFrame(summary_data).to_excel(
                    writer, sheet_name="파라미터", index=False
                )

            print(f"\n  결과 저장: {filepath}")
            return filepath

        except Exception as e:
            print(f"\n  [오류] Excel 저장 실패: {e}")
            # CSV 폴백
            csv_path = out_dir / f"mc_simulation_{base_date}.csv"
            df.to_csv(csv_path, index_label="종목코드", encoding="utf-8-sig")
            print(f"  CSV 폴백 저장: {csv_path}")
            return csv_path

    # ================================================================
    # 유틸리티
    # ================================================================
    @staticmethod
    def _empty_record(candidates: pd.DataFrame, ticker: str) -> dict:
        """데이터 부족 시 빈 레코드"""
        name = candidates.at[ticker, "종목명"] if "종목명" in candidates.columns else ticker
        return {
            "종목명": name,
            "Total_Score": np.nan,
            "드리프트_μ(연율화)": "-",
            "보유기간_τ": np.nan,
            "평균수익률_E[R]": np.nan,
            "중앙값": np.nan,
            "표준편차_σ": np.nan,
            "왜도": np.nan,
            "첨도": np.nan,
            "승률_p": np.nan,
            "기대이익_G̅(%)": np.nan,
            "기대손실_L̅(%)": np.nan,
            "보수적_손절(%)": np.nan,
            "보수적_익절(%)": np.nan,
            "공격적_손절_CVaR(%)": np.nan,
            "공격적_익절_CTG(%)": np.nan,
            "CTG_5%(%)": np.nan,
            "CVaR_5%(%)": np.nan,
            "VaR_5%(%)": np.nan,
            "손익비_GPR": np.nan,
            "Kelly_f*": np.nan,
            "Half_Kelly(%)": np.nan,
            "Go_NoGo": "데이터 부족",
            "미충족조건": "데이터 부족",
            "EGARCH_γ(레버리지)": np.nan,
            "EGARCH_β(지속성)": np.nan,
            "폴백여부": "-",
        }
