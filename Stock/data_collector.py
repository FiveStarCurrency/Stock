"""
멀티팩터 스코어링 모델 - 데이터 수집 모듈

변경: pykrx (KRX API 차단) → FinanceDataReader + OpenDART API
  - 시장 데이터 (시가총액, 주가, 섹터, 거래대금): FinanceDataReader (FDR)
  - 재무 데이터 (BPS, EPS, ROE): OpenDART API (사업보고서 기반)

캐시 정책:
  - OpenDART 조회 결과는 cache/ 디렉터리에 연도별 JSON으로 저장
  - 두 번째 실행부터 API 미호출, 즉시 로드
"""

import io
import json
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import FinanceDataReader as fdr

import config as cfg


class DataCollector:
    """한국 주식시장 데이터 수집기 (FDR + OpenDART)"""

    DART_BASE_URL = "https://opendart.fss.or.kr/api"
    CACHE_DIR = Path("cache")

    def __init__(self, base_date: str | None = None, dart_api_key: str | None = None):
        """
        Parameters
        ----------
        base_date : str, optional
            기준일 (YYYYMMDD). None이면 직전 영업일 자동 탐색.
        dart_api_key : str, optional
            OpenDART API 키. None이면 config.DART_API_KEY 사용.
        """
        if base_date is None:
            base_date = self._find_latest_trading_date()
        self.base_date = base_date
        self.dart_api_key = dart_api_key or getattr(cfg, "DART_API_KEY", "")

        self._corp_code_map: dict | None = None   # {stock_code: corp_code}
        self._listing_cache: pd.DataFrame | None = None  # FDR StockListing 캐시

        self.CACHE_DIR.mkdir(exist_ok=True)
        print(f"[DataCollector] 기준일: {self.base_date}")
        if not self.dart_api_key:
            print("  [경고] DART_API_KEY 미설정 - BPS/EPS/ROE 데이터를 조회할 수 없습니다.")
            print("         config.py 의 DART_API_KEY 에 OpenDART 발급 키를 입력하세요.")

    # ==========================================================
    # 유니버스 구성
    # ==========================================================
    def build_universe(self) -> pd.DataFrame:
        """
        시가총액 상위 N종목 유니버스를 구성합니다.
        금융주, 저유동성 종목을 제외합니다.

        Returns
        -------
        pd.DataFrame
            index=ticker, columns=[종목명, 시가총액, 거래대금, 종가, 섹터]
        """
        print("[1/6] 유니버스 구성 중...")

        cap_all = self._get_all_market_cap()
        print(f"  전체 종목 수: {len(cap_all)}")

        # 금융주 제외
        if cfg.EXCLUDE_FINANCIAL:
            fin_mask = cap_all["섹터"].apply(
                lambda s: any(kw in str(s) for kw in cfg.FINANCIAL_SECTOR_KEYWORDS)
            )
            before = len(cap_all)
            cap_all = cap_all[~fin_mask]
            print(f"  금융주 제외: {before} → {len(cap_all)} ({before - len(cap_all)}개 제외)")

        # 거래대금 0 이하 제거 (비거래 종목)
        cap_all = cap_all[cap_all["거래대금"] > 0]

        # 유동성 필터 (거래대금 하위 20% 제외)
        threshold = cap_all["거래대금"].quantile(cfg.LIQUIDITY_EXCLUDE_PCT)
        before = len(cap_all)
        cap_all = cap_all[cap_all["거래대금"] >= threshold]
        print(f"  유동성 필터: {before} → {len(cap_all)}")

        # 시가총액 상위 N종목
        cap_all = cap_all.nlargest(cfg.UNIVERSE_SIZE, "시가총액")

        # 섹터 매핑 (FDR Dept 컬럼 기반)
        sector_map = self.get_sector_map()
        cap_all["섹터"] = cap_all.index.map(sector_map).fillna("기타")

        print(f"  최종 유니버스: {len(cap_all)}종목")
        return cap_all

    # ==========================================================
    # 현재 시점 펀더멘탈 (BPS, EPS, PER, PBR)
    # ==========================================================
    def get_current_fundamentals(self, tickers: list) -> pd.DataFrame:
        """
        기준일 기준 가장 최근 사업보고서의 BPS, EPS, PER, PBR을 조회합니다.
        - BPS, EPS: OpenDART 사업보고서
        - PER, PBR: 현재가 / EPS, 현재가 / BPS 로 직접 계산

        Returns
        -------
        pd.DataFrame
            index=ticker, columns=[BPS, EPS, PER, PBR, DIV]
        """
        print("[2/6] 펀더멘탈 데이터 조회 중...")
        fiscal_year = self._current_fiscal_year()
        print(f"  사용 사업연도: {fiscal_year}년")

        shares_map = self._get_shares_map()
        prices_map = self._get_prices_map()

        records = {}
        total = len(tickers)
        for i, ticker in enumerate(tickers):
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{total} 처리 중...")

            equity, net_income, eps_direct = self._fetch_dart_data(ticker, fiscal_year)
            shares = shares_map.get(ticker)
            price = float(prices_map.get(ticker, np.nan))

            bps = self._calc_per_share(equity, shares)
            eps = eps_direct if eps_direct is not None else self._calc_per_share(net_income, shares)

            # None → np.nan 으로 통일 (pandas dtype 안정성)
            bps_val = float(bps) if bps is not None else np.nan
            eps_val = float(eps) if eps is not None else np.nan

            per = price / eps_val if np.isfinite(eps_val) and eps_val > 0 and np.isfinite(price) else np.nan
            pbr = price / bps_val if np.isfinite(bps_val) and bps_val > 0 and np.isfinite(price) else np.nan

            records[ticker] = {"BPS": bps_val, "EPS": eps_val, "PER": per, "PBR": pbr, "DIV": np.nan}

        df = pd.DataFrame.from_dict(records, orient="index")
        valid = df[["BPS", "EPS"]].notna().all(axis=1).sum()
        print(f"  조회 완료: {valid}/{total}종목 유효")
        return df

    # ==========================================================
    # 과거 ROE 시계열
    # ==========================================================
    def get_historical_roe(self, tickers: list, years: int | None = None) -> pd.DataFrame:
        """
        과거 N년간 연도별 ROE를 조회합니다.
        ROE ≈ EPS / BPS (OpenDART 사업보고서 기반)

        Returns
        -------
        pd.DataFrame
            index=ticker, columns=[연도1, 연도2, ..., 연도N]
        """
        if years is None:
            years = cfg.ROE_HISTORY_YEARS

        print(f"[3/6] 과거 {years}년 ROE 조회 중...")
        base_year = int(self.base_date[:4])
        shares_map = self._get_shares_map()
        roe_dict: dict[int, pd.Series] = {}

        for year in range(base_year - years, base_year):
            print(f"  {year}년 조회 중...", end=" ", flush=True)
            year_roe: dict[str, float] = {}

            for ticker in tickers:
                equity, net_income, eps_direct = self._fetch_dart_data(ticker, year)
                shares = shares_map.get(ticker)

                bps = self._calc_per_share(equity, shares)
                eps = eps_direct if eps_direct is not None else self._calc_per_share(net_income, shares)

                if bps and bps > 0 and eps is not None:
                    year_roe[ticker] = eps / bps
                else:
                    year_roe[ticker] = np.nan

            valid_count = sum(1 for v in year_roe.values() if v is not None and not np.isnan(v))
            print(f"{valid_count}종목 유효")
            roe_dict[year] = pd.Series(year_roe)

        roe_df = pd.DataFrame(roe_dict).reindex(tickers)
        print(f"  ROE 데이터 완료: {roe_df.notna().any(axis=1).sum()}/{len(tickers)}종목")
        return roe_df

    # ==========================================================
    # 주가 데이터 (β 추정용)
    # ==========================================================
    def get_price_data(self, tickers: list, months: int | None = None) -> pd.DataFrame:
        """
        개별 종목의 일별 종가를 조회합니다. (FDR 기반)

        Returns
        -------
        pd.DataFrame
            index=date, columns=tickers (종가)
        """
        if months is None:
            months = cfg.BETA_LOOKBACK_MONTHS

        start = self._months_ago(months)
        end = self.base_date
        print(f"[4/6] 주가 데이터 조회 중 ({start} ~ {end})...")

        all_prices: dict[str, pd.Series] = {}
        total = len(tickers)
        for i, ticker in enumerate(tickers):
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  {i + 1}/{total} 종목 처리 중...")
            try:
                df = fdr.DataReader(ticker, start, end)
                if not df.empty and "Close" in df.columns:
                    s = df["Close"].copy()
                    s.index = pd.to_datetime(s.index)
                    all_prices[ticker] = s
            except Exception:
                pass

        price_df = pd.DataFrame(all_prices)
        print(f"  주가 데이터 완료: {price_df.shape[1]}종목, {price_df.shape[0]}거래일")
        return price_df

    # ==========================================================
    # VKOSPI (변동성 지수)
    # ==========================================================
    def get_vkospi(self) -> float:
        """
        현재 VKOSPI 수준을 조회합니다. (단위: 포인트)
        VKOSPI 구간에 따라 팩터 가중치가 동적으로 결정됩니다.

        - Yahoo Finance('^VKOSPI')에서 FDR을 통해 조회
        - 조회 실패 시 기본값 20.0 (안정 구간 하단) 반환

        Returns
        -------
        float
            VKOSPI 수준 (예: 18.5, 25.3, 32.0)
        """
        print("[VKOSPI] 변동성 지수 조회 중...")
        try:
            start = self._months_ago(1)
            df = fdr.DataReader("^VKOSPI", start, self.base_date)
            if not df.empty:
                col = "Close" if "Close" in df.columns else df.columns[0]
                val = float(df[col].dropna().iloc[-1])
                print(f"  VKOSPI: {val:.2f}")
                return val
        except Exception as e:
            print(f"  VKOSPI 조회 실패 ({e}) - 기본값 20.0 사용 (안정 구간)")
        return 20.0

    # ==========================================================
    # KOSPI 인덱스 데이터
    # ==========================================================
    def get_kospi_prices(self, months: int | None = None) -> pd.Series:
        """
        KOSPI 종합지수의 일별 종가를 조회합니다. (FDR 기반)

        Returns
        -------
        pd.Series
            index=date, values=종가
        """
        if months is None:
            months = cfg.BETA_LOOKBACK_MONTHS

        start = self._months_ago(months)
        print(f"[5/6] KOSPI 인덱스 조회 중 ({start} ~ {self.base_date})...")
        try:
            df = fdr.DataReader("KS11", start, self.base_date)
            result = df["Close"].copy()
            result.index = pd.to_datetime(result.index)
            print(f"  KOSPI 데이터: {len(result)}거래일")
            return result
        except Exception as e:
            print(f"  KOSPI 조회 실패: {e}")
            return pd.Series(dtype=float)

    # ==========================================================
    # 섹터 매핑
    # ==========================================================
    def get_sector_map(self) -> dict:
        """
        FDR StockListing(DESC)의 Industry(업종) 컬럼을 기반으로 종목→섹터 매핑을 구성합니다.

        Returns
        -------
        dict
            {ticker: sector_name}
        """
        print("[6/6] 섹터 매핑 구성 중...")
        listing = self._get_listing()
        sector_map = dict(
            zip(listing["Code"], listing["Industry"].fillna("기타"))
        )
        sector_map = {k: (v if v else "기타") for k, v in sector_map.items()}
        print(f"  섹터 매핑 완료: {len(sector_map)}종목")
        return sector_map

    # ==========================================================
    # 내부 헬퍼 - FDR 시장 데이터
    # ==========================================================
    def _get_all_market_cap(self) -> pd.DataFrame:
        """KOSPI + KOSDAQ 전종목 시가총액/거래대금/종가 조회 (FDR 기반)"""
        listing = self._get_listing()
        result = pd.DataFrame(
            {
                "종목명": listing["Name"].values,
                "시가총액": pd.to_numeric(listing["Marcap"], errors="coerce").values,
                "거래대금": pd.to_numeric(listing["Amount"], errors="coerce").values,
                "종가": pd.to_numeric(listing["Close"], errors="coerce").values,
                "섹터": listing["Industry"].fillna("기타").values,
            },
            index=listing["Code"].values,
        )
        result.index.name = None
        return result[result["시가총액"].fillna(0) > 0].copy()

    def _get_listing(self) -> pd.DataFrame:
        """
        KOSPI + KOSDAQ 전종목 리스팅 DataFrame 반환 (세션 내 캐시).

        - 시장 데이터 (Marcap, Amount, Close, Stocks): StockListing('KOSPI'/'KOSDAQ')
        - 섹터/업종 정보 (Industry): StockListing('KOSPI-DESC'/'KOSDAQ-DESC')
        두 소스를 Code 기준으로 병합하여 반환합니다.

        최종 컬럼: Code, Name, Marcap, Amount, Close, Stocks, Industry
        """
        if self._listing_cache is not None:
            return self._listing_cache

        # 시장 데이터 (시가총액, 거래대금, 종가, 주식수)
        mkt_frames = []
        for market in ["KOSPI", "KOSDAQ"]:
            try:
                mkt_frames.append(fdr.StockListing(market))
            except Exception as e:
                print(f"  {market} StockListing 실패: {e}")
        if not mkt_frames:
            raise RuntimeError("FDR StockListing 데이터를 가져올 수 없습니다.")
        mkt = pd.concat(mkt_frames, ignore_index=True)
        mkt = mkt[mkt["Code"].str.len() == 6].copy()

        # 업종 정보 (Industry)
        desc_frames = []
        for market in ["KOSPI-DESC", "KOSDAQ-DESC"]:
            try:
                df = fdr.StockListing(market)[["Code", "Industry"]].copy()
                desc_frames.append(df)
            except Exception:
                pass
        if desc_frames:
            desc = pd.concat(desc_frames, ignore_index=True).drop_duplicates("Code")
            mkt = mkt.merge(desc, on="Code", how="left")
        else:
            mkt["Industry"] = np.nan

        mkt["Industry"] = mkt["Industry"].fillna("기타")
        self._listing_cache = mkt
        return self._listing_cache

    def _get_shares_map(self) -> dict:
        """종목코드 → 발행주식수 딕셔너리"""
        listing = self._get_listing()
        return dict(zip(listing["Code"], pd.to_numeric(listing["Stocks"], errors="coerce")))

    def _get_prices_map(self) -> dict:
        """종목코드 → 현재가 딕셔너리"""
        listing = self._get_listing()
        return dict(zip(listing["Code"], pd.to_numeric(listing["Close"], errors="coerce")))

    # ==========================================================
    # 내부 헬퍼 - OpenDART 재무 데이터
    # ==========================================================
    def _fetch_dart_data(
        self, ticker: str, year: int
    ) -> tuple[float | None, float | None, float | None]:
        """
        OpenDART에서 특정 종목/사업연도의 자본총계, 당기순이익, EPS(직접) 조회.
        캐시를 활용하여 동일 (ticker, year) 쌍의 중복 API 호출을 방지합니다.

        Returns
        -------
        (equity, net_income, eps_direct)
            equity      : 자본총계 (원)
            net_income  : 당기순이익 (원)
            eps_direct  : 기본주당이익 (원/주), 없으면 None
        """
        cache_key = f"{ticker}_{year}"
        cache = self._load_dart_cache(year)

        if cache_key in cache:
            d = cache[cache_key]
            return d.get("equity"), d.get("net_income"), d.get("eps_direct")

        if not self.dart_api_key:
            return None, None, None

        corp_code = self._get_corp_code(ticker)
        if not corp_code:
            cache[cache_key] = {"equity": None, "net_income": None, "eps_direct": None}
            self._save_dart_cache(year, cache)
            return None, None, None

        equity = net_income = eps_direct = None

        # 연결재무제표 우선, 없으면 별도재무제표
        for fs_div in ["CFS", "OFS"]:
            try:
                resp = requests.get(
                    f"{self.DART_BASE_URL}/fnlttSinglAcntAll.json",
                    params={
                        "crtfc_key": self.dart_api_key,
                        "corp_code": corp_code,
                        "bsns_year": str(year),
                        "reprt_code": "11011",  # 사업보고서 (연간)
                        "fs_div": fs_div,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                result = resp.json()

                if result.get("status") != "000":
                    continue

                items = result.get("list", [])
                if not items:
                    continue

                equity, net_income, eps_direct = self._parse_dart_accounts(items)
                if equity is not None:
                    break  # 연결재무제표에서 찾으면 종료
            except Exception:
                pass
            time.sleep(0.1)

        cache[cache_key] = {
            "equity": equity,
            "net_income": net_income,
            "eps_direct": eps_direct,
        }
        self._save_dart_cache(year, cache)
        time.sleep(0.2)  # API 부하 방지
        return equity, net_income, eps_direct

    def _parse_dart_accounts(
        self, items: list
    ) -> tuple[float | None, float | None, float | None]:
        """
        재무제표 항목 리스트에서 자본총계, 당기순이익, 기본주당이익 추출.

        - 자본총계: 연결 전체 자본 (NCI 포함, BPS 근사치로 사용)
        - 당기순이익: EPS 직접 계산 시 분자
        - 기본주당이익(손실): 이미 주당 환산값, 단위 혼선 없음

        Returns
        -------
        (equity, net_income, eps_direct)
        """
        # 탐색 우선순위: 더 구체적인 계정명을 앞에 둠
        EQUITY_NAMES = {"자본총계", "자본합계", "총자본"}
        NET_INCOME_NAMES = {"당기순이익", "당기순이익(손실)", "기간순손익", "분기순이익"}
        EPS_KEYWORDS = ["기본주당이익", "기본주당순이익", "주당순이익"]

        equity = net_income = eps_direct = None

        for item in items:
            acct = str(item.get("account_nm", "")).strip()
            raw = item.get("thstrm_amount")
            val = self._parse_amount(raw)

            if equity is None and acct in EQUITY_NAMES:
                equity = val

            if net_income is None and acct in NET_INCOME_NAMES:
                net_income = val

            if eps_direct is None and any(kw in acct for kw in EPS_KEYWORDS):
                eps_direct = val

            if equity is not None and net_income is not None and eps_direct is not None:
                break

        return equity, net_income, eps_direct

    @staticmethod
    def _calc_per_share(amount: float | None, shares: float | None) -> float | None:
        """
        총액 / 주식수 → 주당 금액 계산.

        DART 금액은 원(KRW) 단위가 일반적이나, 일부 기업은 백만원 단위로 기재.
        주당 금액이 1원 미만이면 백만원 단위로 간주하여 ×1,000,000 보정.

        Returns
        -------
        float or None
        """
        if amount is None or shares is None or shares <= 0:
            return None
        per_share = amount / shares
        # 단위 보정: 1원/주 미만이면 백만원 단위로 간주
        if 0 < per_share < 1:
            per_share *= 1_000_000
        return per_share if per_share > 0 else None

    @staticmethod
    def _parse_amount(val) -> float | None:
        """금액 문자열(콤마 포함) → float. 빈 값·대시는 None 반환."""
        if val is None or val == "" or val == "-":
            return None
        try:
            return float(str(val).replace(",", "").replace(" ", ""))
        except (ValueError, TypeError):
            return None

    # ==========================================================
    # 내부 헬퍼 - OpenDART 기업코드 관리
    # ==========================================================
    def _get_corp_code(self, ticker: str) -> str | None:
        """종목코드(6자리) → DART 고유번호(corp_code) 반환"""
        if self._corp_code_map is None:
            self._load_corp_codes()
        return self._corp_code_map.get(ticker)  # type: ignore[union-attr]

    def _load_corp_codes(self) -> None:
        """
        OpenDART 전체 기업코드 XML ZIP을 다운로드하여 {stock_code: corp_code} 매핑 생성.
        한 번 로드 후 cache/corp_codes.json 에 저장하여 재사용.
        """
        cache_file = self.CACHE_DIR / "corp_codes.json"

        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                self._corp_code_map = json.load(f)
            print(f"  기업코드 캐시 로드: {len(self._corp_code_map)}개")
            return

        if not self.dart_api_key:
            print("  DART API 키 없음 - 기업코드 조회 불가")
            self._corp_code_map = {}
            return

        print("  OpenDART 기업코드 다운로드 중...", flush=True)
        try:
            resp = requests.get(
                f"{self.DART_BASE_URL}/corpCode.xml",
                params={"crtfc_key": self.dart_api_key},
                timeout=30,
            )
            resp.raise_for_status()

            with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                xml_data = z.read("CORPCODE.xml").decode("utf-8")

            root = ET.fromstring(xml_data)
            corp_map: dict[str, str] = {}
            for item in root.findall("list"):
                stock_code = (item.findtext("stock_code") or "").strip()
                corp_code = (item.findtext("corp_code") or "").strip()
                if len(stock_code) == 6:
                    corp_map[stock_code] = corp_code

            self._corp_code_map = corp_map
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(corp_map, f, ensure_ascii=False)
            print(f"  기업코드 로드 완료: {len(corp_map)}개")

        except Exception as e:
            print(f"  기업코드 로드 실패: {e}")
            self._corp_code_map = {}

    # ==========================================================
    # 내부 헬퍼 - DART 캐시 I/O
    # ==========================================================
    def _load_dart_cache(self, year: int, cache_name: str = "dart") -> dict:
        """연도별 DART 조회 캐시 로드"""
        cache_file = self.CACHE_DIR / f"{cache_name}_{year}.json"
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_dart_cache(self, year: int, cache: dict, cache_name: str = "dart") -> None:
        """연도별 DART 조회 캐시 저장"""
        cache_file = self.CACHE_DIR / f"{cache_name}_{year}.json"
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

    # ==========================================================
    # 품질 점수용 재무 데이터
    # ==========================================================
    def get_quality_financials(self, tickers: list) -> pd.DataFrame:
        """
        품질 점수 (Q_i) 산출에 필요한 재무 데이터를 조회합니다.
        OpenDART fnlttSinglAcntAll 에서 IS / BS / CF 계정을 통합 파싱합니다.

        Returns
        -------
        pd.DataFrame
            index=ticker
            columns=[ operating_profit, pretax_income, tax_expense, net_income,
                      total_assets, total_liabilities, equity, interest_debt,
                      operating_cf, capex,
                      prev_operating_profit, prev_total_assets,
                      prev_equity, prev_interest_debt ]
        """
        print("[Q-DATA] 품질 재무 데이터 조회 중...")
        fiscal_year = self._current_fiscal_year()
        print(f"  사용 사업연도: {fiscal_year}년")

        records = {}
        total = len(tickers)
        for i, ticker in enumerate(tickers):
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{total} 처리 중...")
            records[ticker] = self._fetch_dart_quality_data(ticker, fiscal_year)

        df = pd.DataFrame.from_dict(records, orient="index")
        # None -> np.nan 통일
        df = df.apply(pd.to_numeric, errors="coerce")

        valid = df["operating_profit"].notna().sum()
        print(f"  품질 재무 조회 완료: {valid}/{total}종목 유효 (영업이익 기준)")
        return df

    def _fetch_dart_quality_data(self, ticker: str, year: int) -> dict:
        """
        품질 지표용 IS / BS / CF 통합 재무 데이터 조회.
        cache/dart_quality_{year}.json 에 캐시합니다.
        """
        EMPTY: dict = {
            "operating_profit":      None,
            "pretax_income":         None,
            "tax_expense":           None,
            "net_income":            None,
            "total_assets":          None,
            "total_liabilities":     None,
            "equity":                None,
            "interest_debt":         None,
            "operating_cf":          None,
            "capex":                 None,
            "prev_operating_profit": None,
            "prev_total_assets":     None,
            "prev_equity":           None,
            "prev_interest_debt":    None,
        }

        cache_key = f"{ticker}_{year}"
        cache = self._load_dart_cache(year, cache_name="dart_quality")

        if cache_key in cache:
            return cache[cache_key]

        if not self.dart_api_key:
            return EMPTY.copy()

        corp_code = self._get_corp_code(ticker)
        if not corp_code:
            cache[cache_key] = EMPTY.copy()
            self._save_dart_cache(year, cache, cache_name="dart_quality")
            return EMPTY.copy()

        result = EMPTY.copy()

        for fs_div in ["CFS", "OFS"]:
            try:
                resp = requests.get(
                    f"{self.DART_BASE_URL}/fnlttSinglAcntAll.json",
                    params={
                        "crtfc_key": self.dart_api_key,
                        "corp_code": corp_code,
                        "bsns_year": str(year),
                        "reprt_code": "11011",
                        "fs_div": fs_div,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                data = resp.json()

                if data.get("status") != "000":
                    continue

                items = data.get("list", [])
                if not items:
                    continue

                parsed = self._parse_quality_accounts(items)
                # 핵심 계정 중 하나라도 있으면 채택
                if parsed.get("operating_profit") is not None or parsed.get("total_assets") is not None:
                    result = parsed
                    break
            except Exception:
                pass
            time.sleep(0.1)

        cache[cache_key] = result
        self._save_dart_cache(year, cache, cache_name="dart_quality")
        time.sleep(0.2)
        return result

    def _parse_quality_accounts(self, items: list) -> dict:
        """
        fnlttSinglAcntAll 응답 항목에서 품질 지표 계정을 추출합니다.

        sj_div 구분:
          IS / CIS : 손익계산서 (영업이익, 법인세비용, 당기순이익)
          BS       : 재무상태표 (자산/부채/자본, 이자부부채 구성항목)
          CF       : 현금흐름표 (영업CF, CAPEX)

        이자부부채 = 단기차입금 + 유동성장기부채 + 장기차입금 + 사채
        thstrm_amount : 당기, frmtrm_amount : 전기
        """
        # 결과 버킷
        r: dict = {
            "operating_profit":      None,
            "pretax_income":         None,
            "tax_expense":           None,
            "net_income":            None,
            "total_assets":          None,
            "total_liabilities":     None,
            "equity":                None,
            "operating_cf":          None,
            "capex":                 None,
            # 이자부부채 구성요소 (나중에 합산)
            "_stb":  0.0,  # 단기차입금
            "_cltd": 0.0,  # 유동성장기부채
            "_ltb":  0.0,  # 장기차입금
            "_bp":   0.0,  # 사채
            # prev year
            "prev_operating_profit": None,
            "prev_total_assets":     None,
            "prev_equity":           None,
            "_prev_stb":  0.0,
            "_prev_cltd": 0.0,
            "_prev_ltb":  0.0,
            "_prev_bp":   0.0,
        }

        for item in items:
            acct = str(item.get("account_nm", "")).strip()
            sj = str(item.get("sj_div", "")).strip().upper()
            curr = self._parse_amount(item.get("thstrm_amount"))
            prev = self._parse_amount(item.get("frmtrm_amount"))

            # ---------- IS / CIS ----------
            if sj in ("IS", "CIS"):
                if r["operating_profit"] is None and acct in ("영업이익", "영업이익(손실)"):
                    r["operating_profit"] = curr
                    r["prev_operating_profit"] = prev
                if r["net_income"] is None and acct in (
                    "당기순이익", "당기순이익(손실)", "기간순손익",
                    "분기순이익", "반기순이익",
                ):
                    r["net_income"] = curr
                if r["tax_expense"] is None and "법인세비용" in acct and "차감전" not in acct:
                    r["tax_expense"] = curr
                if r["pretax_income"] is None and "법인세비용차감전" in acct:
                    r["pretax_income"] = curr

            # ---------- BS ----------
            elif sj == "BS":
                if r["total_assets"] is None and acct in ("자산총계", "자산합계", "총자산"):
                    r["total_assets"] = curr
                    r["prev_total_assets"] = prev
                if r["total_liabilities"] is None and acct in ("부채총계", "부채합계", "총부채"):
                    r["total_liabilities"] = curr
                if r["equity"] is None and acct in ("자본총계", "자본합계", "총자본"):
                    r["equity"] = curr
                    r["prev_equity"] = prev
                # 이자부부채 구성 (None -> 0 변환)
                if acct == "단기차입금":
                    r["_stb"] += curr or 0
                    r["_prev_stb"] += prev or 0
                if acct in ("유동성장기부채", "유동성장기차입금", "유동성장기채무"):
                    r["_cltd"] += curr or 0
                    r["_prev_cltd"] += prev or 0
                if acct in ("장기차입금",):
                    r["_ltb"] += curr or 0
                    r["_prev_ltb"] += prev or 0
                if acct in ("사채", "장기사채", "신주인수권부사채"):
                    r["_bp"] += curr or 0
                    r["_prev_bp"] += prev or 0

            # ---------- CF ----------
            elif sj == "CF":
                if r["operating_cf"] is None and any(
                    kw in acct for kw in [
                        "영업활동으로 인한 현금흐름",
                        "영업활동현금흐름",
                        "영업활동으로인한현금흐름",
                    ]
                ):
                    r["operating_cf"] = curr
                if r["capex"] is None and any(
                    kw in acct for kw in [
                        "유형자산의 취득",
                        "유형자산취득",
                        "유형자산 취득",
                    ]
                ):
                    r["capex"] = curr

        # 이자부부채 합산
        interest_debt = r.pop("_stb") + r.pop("_cltd") + r.pop("_ltb") + r.pop("_bp")
        prev_interest_debt = (
            r.pop("_prev_stb") + r.pop("_prev_cltd")
            + r.pop("_prev_ltb") + r.pop("_prev_bp")
        )
        r["interest_debt"]      = interest_debt if interest_debt > 0 else None
        r["prev_interest_debt"] = prev_interest_debt if prev_interest_debt > 0 else None

        return r

    # ==========================================================
    # 내부 헬퍼 - 날짜 유틸리티
    # ==========================================================
    def _find_latest_trading_date(self) -> str:
        """최근 영업일 탐색 (KOSPI 인덱스로 확인)"""
        dt = datetime.now()
        for _ in range(10):
            date_str = dt.strftime("%Y%m%d")
            try:
                df = fdr.DataReader("KS11", date_str, date_str)
                if not df.empty:
                    return date_str
            except Exception:
                pass
            dt -= timedelta(days=1)
        return (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")

    def _current_fiscal_year(self) -> int:
        """
        기준일 기준 가장 최근 사용 가능한 사업보고서 연도.
        - 4월 이후: 전년도 보고서 사용 가능 (3월 말 제출 마감)
        - 1~3월: 전전년도 보고서 사용 (전년도 보고서 미발행)
        """
        year = int(self.base_date[:4])
        month = int(self.base_date[4:6])
        return year - 1 if month >= 4 else year - 2

    def _months_ago(self, months: int) -> str:
        """기준일로부터 N개월 전 날짜 (YYYYMMDD)"""
        dt = datetime.strptime(self.base_date, "%Y%m%d") - timedelta(days=months * 30)
        return dt.strftime("%Y%m%d")
