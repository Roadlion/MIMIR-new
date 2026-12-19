# backend/app/analytics/options_data.py
import time
import threading
import yfinance as yf
import pandas as pd
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Dict, Optional, Tuple

try:
    from curl_cffi.requests import Session as CurlSession
    def _get_yf_session():
        sess = CurlSession(impersonate="chrome")
        sess.verify = False
        sess.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
        })
        return sess
except Exception:
    def _get_yf_session():
        return None

@dataclass
class OptionContract:
    strike: float
    bid: float
    ask: float
    mid: float
    last: float
    volume: int
    open_interest: int
    implied_volatility: float
    in_the_money: bool
    days_to_expiry: int
    contract_symbol: str
    
    @property
    def bid_ask_spread_pct(self) -> float:
        if self.mid <= 0:
            return 0.0
        return (self.ask - self.bid) / self.mid
    
    @property  
    def liquidity_grade(self) -> str:
        if self.volume > 1000 and self.open_interest > 5000 and self.bid_ask_spread_pct < 0.1:
            return 'HIGH'
        elif self.volume > 100 or self.open_interest > 500:
            return 'MEDIUM'
        return 'LOW'


@dataclass
class OptionsChain:
    ticker: str
    underlying_price: float
    expirations: List[date]
    calls: Dict[date, List[OptionContract]]
    puts: Dict[date, List[OptionContract]]
    fetched_at: datetime


class OptionsDataProvider(ABC):
    @abstractmethod
    def fetch_chain(self, ticker: str) -> OptionsChain:
        pass

    @abstractmethod
    def fetch_underlying_price(self, ticker: str) -> float:
        pass

    @abstractmethod
    def get_expirations(self, ticker: str) -> List[date]:
        pass

    def fetch_targeted_chain(
        self,
        ticker: str,
        target_days_list: Optional[List[int]] = None,
        earnings_date: Optional[date] = None,
        underlying_price: Optional[float] = None
    ) -> OptionsChain:
        """Fetch options chain for targeted expirations; defaults to full chain."""
        return self.fetch_chain(ticker)


class YFinanceOptionsProvider(OptionsDataProvider):
    def fetch_underlying_price(self, ticker: str) -> float:
        session = _get_yf_session()
        try:
            print(f"[CASINO_OPTIONS] Fetching underlying price for {ticker} from yfinance")
            t = yf.Ticker(ticker, session=session) if session else yf.Ticker(ticker)
            history = t.history(period="1d")
            if not history.empty and 'Close' in history:
                return float(history['Close'].iloc[-1])
            info = t.info or {}
            if 'currentPrice' in info and info['currentPrice']:
                return float(info['currentPrice'])
            elif 'regularMarketPrice' in info and info['regularMarketPrice']:
                return float(info['regularMarketPrice'])
        except Exception as e:
            print(f"[CASINO_OPTIONS] Error fetching underlying price for {ticker} from yfinance: {e}")

        # DB Fallback
        try:
            from .signal_fusion import get_recent_prices
            df = get_recent_prices(ticker, days=10)
            if df is not None and not df.empty and 'close' in df:
                price = float(df['close'].iloc[-1])
                print(f"[CASINO_OPTIONS] Fetched underlying price from DB for {ticker}: {price}")
                return price
        except Exception as ex:
            print(f"[CASINO_OPTIONS] DB fallback price error for {ticker}: {ex}")

        raise ValueError(f"Could not fetch underlying price for {ticker}")

    def get_expirations(self, ticker: str) -> List[date]:
        try:
            session = _get_yf_session()
            print(f"[CASINO_OPTIONS] Fetching expirations for {ticker} from yfinance")
            t = yf.Ticker(ticker, session=session) if session else yf.Ticker(ticker)
            opts = t.options
            if not opts:
                print(f"[CASINO_OPTIONS] Warning: No options available for {ticker}")
                return []
            return [datetime.strptime(d, '%Y-%m-%d').date() for d in opts]
        except Exception as e:
            print(f"[CASINO_OPTIONS] Error fetching expirations for {ticker}: {e}")
            raise

    def _row_to_contract(self, row: dict, dte: int) -> OptionContract:
        bid = float(row.get('bid', 0.0) if not pd.isna(row.get('bid')) else 0.0)
        ask = float(row.get('ask', 0.0) if not pd.isna(row.get('ask')) else 0.0)
        mid = (bid + ask) / 2
        
        iv = row.get('impliedVolatility', 0.0)
        if pd.isna(iv) or iv is None or iv < 0.001:
            iv = 0.0
            
        return OptionContract(
            strike=float(row.get('strike', 0.0)),
            bid=bid,
            ask=ask,
            mid=mid,
            last=float(row.get('lastPrice', 0.0) if not pd.isna(row.get('lastPrice')) else 0.0),
            volume=int(row.get('volume', 0) if not pd.isna(row.get('volume')) else 0),
            open_interest=int(row.get('openInterest', 0) if not pd.isna(row.get('openInterest')) else 0),
            implied_volatility=float(iv),
            in_the_money=bool(row.get('inTheMoney', False)),
            days_to_expiry=dte,
            contract_symbol=str(row.get('contractSymbol', ''))
        )

    def fetch_chain(self, ticker: str) -> OptionsChain:
        try:
            session = _get_yf_session()
            print(f"[CASINO_OPTIONS] Fetching full options chain for {ticker} from yfinance")
            t = yf.Ticker(ticker, session=session) if session else yf.Ticker(ticker)
            underlying = self.fetch_underlying_price(ticker)
            str_dates = t.options
            
            expirations = []
            calls = {}
            puts = {}
            
            today = date.today()
            
            for d in str_dates:
                exp_date = datetime.strptime(d, '%Y-%m-%d').date()
                expirations.append(exp_date)
                dte = (exp_date - today).days
                
                try:
                    chain = t.option_chain(d)
                except Exception as e:
                    print(f"[CASINO_OPTIONS] Warning: Could not fetch chain for {ticker} exp {d}: {e}")
                    calls[exp_date] = []
                    puts[exp_date] = []
                    continue
                    
                calls_df = getattr(chain, "calls", None)
                puts_df = getattr(chain, "puts", None)
                calls[exp_date] = (
                    [self._row_to_contract(r.to_dict(), dte) for _, r in calls_df.iterrows()]
                    if calls_df is not None and not calls_df.empty
                    else []
                )
                puts[exp_date] = (
                    [self._row_to_contract(r.to_dict(), dte) for _, r in puts_df.iterrows()]
                    if puts_df is not None and not puts_df.empty
                    else []
                )
                
            return OptionsChain(
                ticker=ticker,
                underlying_price=underlying,
                expirations=expirations,
                calls=calls,
                puts=puts,
                fetched_at=datetime.now()
            )
        except Exception as e:
            print(f"[CASINO_OPTIONS] Error fetching chain for {ticker}: {e}")
            raise

    def fetch_targeted_chain(
        self,
        ticker: str,
        target_days_list: Optional[List[int]] = None,
        earnings_date: Optional[date] = None,
        underlying_price: Optional[float] = None
    ) -> OptionsChain:
        """Fetch only the 1-2 needed expirations instead of the entire expiration calendar."""
        try:
            session = _get_yf_session()
            t = yf.Ticker(ticker, session=session) if session else yf.Ticker(ticker)
            underlying = (
                float(underlying_price)
                if (underlying_price is not None and underlying_price > 0)
                else self.fetch_underlying_price(ticker)
            )
            str_dates = t.options
            if not str_dates:
                raise ValueError(f"No options expirations available for {ticker}")

            today = date.today()
            parsed = []
            for d_str in str_dates:
                try:
                    exp_dt = datetime.strptime(d_str, '%Y-%m-%d').date()
                    if exp_dt > today:
                        parsed.append((exp_dt, d_str))
                except Exception:
                    continue

            if not parsed:
                raise ValueError(f"No future options expirations available for {ticker}")

            parsed.sort(key=lambda item: item[0])
            selected: Dict[date, str] = {}

            if earnings_date and earnings_date >= today:
                post_earnings = [item for item in parsed if item[0] >= earnings_date]
                if post_earnings:
                    selected[post_earnings[0][0]] = post_earnings[0][1]

            for td in (target_days_list or [21, 28]):
                best_exp, best_str = min(parsed, key=lambda item: abs((item[0] - today).days - td))
                selected[best_exp] = best_str

            def _fetch_one(item: Tuple[date, str]):
                exp_dt, d_str = item
                dte = (exp_dt - today).days
                local_sess = _get_yf_session()
                local_ticker = yf.Ticker(ticker, session=local_sess) if local_sess else yf.Ticker(ticker)
                chain = local_ticker.option_chain(d_str)
                calls_df = getattr(chain, "calls", None)
                puts_df = getattr(chain, "puts", None)
                exp_calls = (
                    [self._row_to_contract(r.to_dict(), dte) for _, r in calls_df.iterrows()]
                    if calls_df is not None and not calls_df.empty
                    else []
                )
                exp_puts = (
                    [self._row_to_contract(r.to_dict(), dte) for _, r in puts_df.iterrows()]
                    if puts_df is not None and not puts_df.empty
                    else []
                )
                return exp_dt, exp_calls, exp_puts

            calls: Dict[date, List[OptionContract]] = {}
            puts: Dict[date, List[OptionContract]] = {}
            items = list(selected.items())

            if len(items) == 1:
                exp_dt, exp_calls, exp_puts = _fetch_one(items[0])
                calls[exp_dt] = exp_calls
                puts[exp_dt] = exp_puts
            else:
                with ThreadPoolExecutor(max_workers=min(len(items), 3)) as executor:
                    for exp_dt, exp_calls, exp_puts in executor.map(_fetch_one, items):
                        calls[exp_dt] = exp_calls
                        puts[exp_dt] = exp_puts

            return OptionsChain(
                ticker=ticker,
                underlying_price=underlying,
                expirations=sorted(selected.keys()),
                calls=calls,
                puts=puts,
                fetched_at=datetime.now()
            )
        except Exception as e:
            print(f"[CASINO_OPTIONS] Error fetching targeted chain for {ticker}: {e}")
            raise


class SyntheticOptionsProvider(OptionsDataProvider):
    DEFAULT_PRICES: Dict[str, float] = {
        'AAPL': 225.0, 'MSFT': 440.0, 'NVDA': 120.0, 'TSLA': 240.0,
        'AMZN': 185.0, 'GOOGL': 175.0, 'META': 500.0, 'SPY': 550.0,
        'QQQ': 480.0, 'IWM': 220.0
    }

    def fetch_underlying_price(self, ticker: str) -> float:
        if ticker.upper() in self.DEFAULT_PRICES:
            return self.DEFAULT_PRICES[ticker.upper()]
        try:
            from .signal_fusion import get_recent_prices
            df = get_recent_prices(ticker, days=10)
            if df is not None and not df.empty and 'close' in df:
                return float(df['close'].iloc[-1])
        except Exception:
            pass
        return 150.0

    def get_expirations(self, ticker: str) -> List[date]:
        from datetime import timedelta
        today = date.today()
        return [
            today + timedelta(days=30),
            today + timedelta(days=60),
            today + timedelta(days=90)
        ]

    def fetch_chain(self, ticker: str) -> OptionsChain:
        from datetime import timedelta
        underlying = self.fetch_underlying_price(ticker)
        expirations = self.get_expirations(ticker)
        today = date.today()
        calls: Dict[date, List[OptionContract]] = {}
        puts: Dict[date, List[OptionContract]] = {}

        for exp in expirations:
            dte = (exp - today).days
            calls[exp] = []
            puts[exp] = []
            
            strikes = [round(underlying * f, 1) for f in [0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15]]
            for s in strikes:
                dist = abs(s - underlying) / underlying
                call_prem = max(0.5, (underlying - s) + underlying * 0.05 * (1 - dist))
                put_prem = max(0.5, (s - underlying) + underlying * 0.05 * (1 - dist))
                
                calls[exp].append(OptionContract(
                    strike=s, bid=round(call_prem * 0.95, 2), ask=round(call_prem * 1.05, 2),
                    mid=round(call_prem, 2), last=round(call_prem, 2), volume=1500,
                    open_interest=5000, implied_volatility=0.28, in_the_money=(s < underlying),
                    days_to_expiry=dte, contract_symbol=f"{ticker}{exp.strftime('%y%m%d')}C{int(s*1000)}"
                ))
                puts[exp].append(OptionContract(
                    strike=s, bid=round(put_prem * 0.95, 2), ask=round(put_prem * 1.05, 2),
                    mid=round(put_prem, 2), last=round(put_prem, 2), volume=1500,
                    open_interest=5000, implied_volatility=0.28, in_the_money=(s > underlying),
                    days_to_expiry=dte, contract_symbol=f"{ticker}{exp.strftime('%y%m%d')}P{int(s*1000)}"
                ))

        return OptionsChain(
            ticker=ticker,
            underlying_price=underlying,
            expirations=expirations,
            calls=calls,
            puts=puts,
            fetched_at=datetime.now()
        )


class OptionsDataService:
    def __init__(self, providers: List[OptionsDataProvider]):
        self.providers = providers
        self._cache_chain: Dict[str, Tuple[OptionsChain, float]] = {}
        self._cache_targeted: Dict[Tuple, Tuple[OptionsChain, float]] = {}
        self._lock = threading.Lock()
        self._ttl_seconds = 300  # 5 minutes

    def fetch_chain(self, ticker: str) -> OptionsChain:
        with self._lock:
            now = time.time()
            if ticker in self._cache_chain:
                chain, timestamp = self._cache_chain[ticker]
                if now - timestamp < self._ttl_seconds:
                    print(f"[CASINO_OPTIONS] Cache hit for chain {ticker}")
                    return chain
                    
        for provider in self.providers:
            try:
                chain = provider.fetch_chain(ticker)
                with self._lock:
                    self._cache_chain[ticker] = (chain, time.time())
                return chain
            except Exception as e:
                print(f"[CASINO_OPTIONS] Provider {provider.__class__.__name__} failed for chain {ticker}: {e}")
                
        raise Exception(f"All providers failed to fetch chain for {ticker}")

    def fetch_targeted_chain(
        self,
        ticker: str,
        target_days_list: Optional[List[int]] = None,
        earnings_date: Optional[date] = None,
        underlying_price: Optional[float] = None
    ) -> OptionsChain:
        """Return full cached chain if warm, otherwise fetch only targeted expirations."""
        target_key = tuple(sorted(set(target_days_list or [21, 28])))
        cache_key = (ticker.upper(), target_key, earnings_date)

        with self._lock:
            now = time.time()
            if ticker in self._cache_chain:
                chain, timestamp = self._cache_chain[ticker]
                if now - timestamp < self._ttl_seconds:
                    return chain
            if cache_key in self._cache_targeted:
                chain, timestamp = self._cache_targeted[cache_key]
                if now - timestamp < self._ttl_seconds:
                    return chain

        for provider in self.providers:
            try:
                chain = provider.fetch_targeted_chain(
                    ticker,
                    target_days_list=list(target_key),
                    earnings_date=earnings_date,
                    underlying_price=underlying_price
                )
                with self._lock:
                    self._cache_targeted[cache_key] = (chain, time.time())
                return chain
            except Exception as e:
                print(f"[CASINO_OPTIONS] Provider {provider.__class__.__name__} failed for targeted chain {ticker}: {e}")

        raise Exception(f"All providers failed to fetch targeted chain for {ticker}")

    def fetch_underlying_price(self, ticker: str) -> float:
        for provider in self.providers:
            try:
                return provider.fetch_underlying_price(ticker)
            except Exception as e:
                print(f"[CASINO_OPTIONS] Provider {provider.__class__.__name__} failed for underlying {ticker}: {e}")
        raise Exception(f"All providers failed to fetch underlying price for {ticker}")

    def get_expirations(self, ticker: str) -> List[date]:
        for provider in self.providers:
            try:
                return provider.get_expirations(ticker)
            except Exception as e:
                print(f"[CASINO_OPTIONS] Provider {provider.__class__.__name__} failed for expirations {ticker}: {e}")
        raise Exception(f"All providers failed to fetch expirations for {ticker}")


_options_service: Optional[OptionsDataService] = None

def get_options_service() -> OptionsDataService:
    global _options_service
    if _options_service is None:
        _options_service = OptionsDataService([YFinanceOptionsProvider(), SyntheticOptionsProvider()])
    return _options_service
