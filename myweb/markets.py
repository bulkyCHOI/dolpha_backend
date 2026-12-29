"""Company.market 값 상수.

ETF는 Company에 market="ETF"로 함께 저장한다(일봉은 StockOHLCV 공용).
주식 전용 화면·집계는 ETF_MARKET을 제외하거나 KR_STOCK_MARKETS로 걸러야 한다.
"""

ETF_MARKET = "ETF"
KR_STOCK_MARKETS = ("KOSPI", "KOSDAQ", "KONEX")
