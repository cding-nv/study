import requests

# 设置API密钥和请求URL
api_key = 'ak_live_63a01b9143d34ab882e13886cf6eb2e1_47462090_ed303532cba61183cf52e418888262aa7fd28db9aee28fcf95dfc1338b440a6e'
symbol = 'NVDA'  # 股票代码
url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&apikey={api_key}'

# 发送请求并获取数据
response = requests.get(url)
data = response.json()

# 提取并打印数据
time_series = data['Time Series (Daily)']
for date, values in time_series.items():
    print(
        f"日期: {date}, "
        f"开盘价: {values['1. open']}, "
        f"最高价: {values['2. high']}, "
        f"最低价: {values['3. low']}, "
        f"收盘价: {values['4. close']}, "
        f"成交量: {values['5. volume']}"
    )
