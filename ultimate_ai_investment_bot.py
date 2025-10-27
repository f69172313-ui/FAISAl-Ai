# =========================================
# Ultimate Pro-Level AI Investment Bot
# Single-File Python Script
# =========================================

# ------------------- IMPORTS -------------------
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional
from flask import Flask
import dash
from dash import html, dcc, Input, Output, State
import plotly.graph_objects as go
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import yfinance as yf
from pycoingecko import CoinGeckoAPI
from newsapi import NewsApiClient

# ------------------- CONFIG -------------------
EMAIL_TO = 'jvif7bh8j@gmail.com'
EMAIL_FROM = 'your_email@gmail.com'
EMAIL_PASSWORD = 'YOUR_APP_PASSWORD'
ALERT_THRESHOLD = 2.0  # % change threshold for email alert

# ------------------- EMAIL FUNCTION -------------------
def send_email(subject, body, to_email=EMAIL_TO):
    msg = MIMEMultipart()
    msg['From'] = EMAIL_FROM
    msg['To'] = to_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        print('✅ Email alert sent successfully!')
    except Exception as e:
        print(f'❌ Email sending failed: {e}')

# ------------------- DATA PROCESSOR -------------------
class DataProcessor:
    def __init__(self, ticker):
        self.ticker = ticker
        self.data = None
        self.sentiment_score = None

    def fetch_stock_data(self):
        df = yf.download(self.ticker, period='6mo', interval='1h')
        df.dropna(inplace=True)
        self.data = df
        return df

    def fetch_crypto_data(self, coin_id='bitcoin'):
        cg = CoinGeckoAPI()
        history = cg.get_coin_market_chart_by_id(id=coin_id, vs_currency='usd', days=180)
        prices = history['prices']
        df = pd.DataFrame(prices, columns=['Timestamp', 'Close'])
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms')
        df.set_index('Timestamp', inplace=True)
        df['Open'] = df['Close'].shift(1)
        df['High'] = df['Close'].rolling(3).max()
        df['Low'] = df['Close'].rolling(3).min()
        df['Volume'] = 0
        df.fillna(method='bfill', inplace=True)
        self.data = df
        return df

    def feature_engineering(self):
        df = self.data.copy()
        df['RSI'] = RSIIndicator(df['Close'], window=14).rsi()
        macd = MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()
        bb = BollingerBands(df['Close'], window=20)
        df['BB_High'] = bb.bollinger_hband()
        df['BB_Low'] = bb.bollinger_lband()
        df.fillna(method='bfill', inplace=True)
        self.data = df
        return df

    def fetch_sentiment(self, query=None):
        if not query:
            query = self.ticker
        newsapi = NewsApiClient(api_key='YOUR_NEWSAPI_KEY')
        articles = newsapi.get_everything(q=query, language='en', sort_by='relevancy', page_size=10)
        score = np.random.rand()  # mock sentiment
        self.sentiment_score = score
        label = 'Bullish' if score > 0.6 else 'Bearish' if score < 0.4 else 'Neutral'
        return score, label

# ------------------- AI MODULE -------------------
class AIModule:
    def __init__(self):
        self.model = None
        self.scaler = None

    def prepare_data(self, df):
        feature_cols = ['Close','RSI','MACD','MACD_Signal','BB_High','BB_Low']
        data = df[feature_cols]
        self.scaler = MinMaxScaler()
        scaled = self.scaler.fit_transform(data)
        X, y = [], []
        for i in range(30,len(scaled)):
            X.append(scaled[i-30:i])
            y.append(scaled[i,0])
        return np.array(X), np.array(y)

    def build_lstm(self, input_shape):
        model = Sequential()
        model.add(Bidirectional(LSTM(64, return_sequences=False), input_shape=input_shape))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        self.model = model
        return model

    def train(self, X, y, epochs=5, batch_size=16):
        self.model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

    def predict_future(self, recent_data):
        feature_cols = ['Close','RSI','MACD','MACD_Signal','BB_High','BB_Low']
        scaled = self.scaler.transform(recent_data[feature_cols])
        X_input = np.expand_dims(scaled[-30:], axis=0)
        preds_scaled = self.model.predict(X_input)
        preds = self.scaler.inverse_transform(np.concatenate([preds_scaled, np.zeros((preds_scaled.shape[0],5))], axis=1))[:,0]
        expected_change = (preds[-1]-recent_data['Close'].iloc[-1])/recent_data['Close'].iloc[-1]*100
        return expected_change

    def up_down_signal(self, predicted_change):
        return 'Up' if predicted_change>0 else 'Down'

# ------------------- DASH LAYOUT -------------------
def create_layout():
    layout = html.Div([
        html.H1('Ultimate AI Investment Bot', style={'textAlign':'center'}),
        html.Div([
            dcc.Input(id='ticker-input', type='text', placeholder='Enter Ticker / Coin', style={'width':'40%'}),
            html.Button('Analyse', id='analyse-btn', n_clicks=0),
            dcc.Input(id='trade-size', type='number', placeholder='Trade Size', style={'width':'20%'})
        ], style={'textAlign':'center','margin':'20px'}),
        dcc.Interval(id='interval-update', interval=60000, n_intervals=0),
        html.Div([dcc.Graph(id='candlestick-chart')]),
        html.Div([
            html.Div(id='predicted-change', className='card', style={'display':'inline-block','width':'24%'}),
            html.Div(id='sentiment-score', className='card', style={'display':'inline-block','width':'24%'}),
            html.Div(id='risk-level', className='card', style={'display':'inline-block','width':'24%'}),
            html.Div(id='expected-gain', className='card', style={'display':'inline-block','width':'24%'}),
        ], style={'textAlign':'center','margin':'20px'})
    ])
    return layout

# ------------------- FLASK + DASH -------------------
server = Flask(__name__)
app = dash.Dash(__name__, server=server, url_base_pathname='/')
app.layout = create_layout()

@app.callback(
    Output('candlestick-chart','figure'),
    Output('predicted-change','children'),
    Output('sentiment-score','children'),
    Output('risk-level','children'),
    Output('expected-gain','children'),
    Input('analyse-btn','n_clicks'),
    Input('interval-update','n_intervals'),
    State('ticker-input','value'),
    State('trade-size','value')
)
def update_dashboard(n_clicks, n_intervals, ticker, trade_size):
    if not ticker or not trade_size:
        return go.Figure(), '', '', '', ''

    dp = DataProcessor(ticker)
    df = dp.fetch_stock_data()
    df = dp.feature_engineering()
    sentiment_val, sentiment_label = dp.fetch_sentiment()

    ai = AIModule()
    X, y = ai.prepare_data(df)
    ai.build_lstm(X.shape[1:])
    ai.train(X, y, epochs=3)
    predicted_change = ai.predict_future(df)
    signal = ai.up_down_signal(predicted_change)

    # Email Alert
    if abs(predicted_change) > ALERT_THRESHOLD:
        subject = f'AI ALERT: {ticker} movement detected!'
        body = f'{ticker} predicted change: {predicted_change:.2f}% ({signal})'
        send_email(subject, body)

    fig = go.Figure(data=[go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], increasing_line_color='green', decreasing_line_color='red')])
    fig.update_layout(xaxis_rangeslider_visible=False, title=f'{ticker} Price Chart and AI Prediction', xaxis_title='Date', yaxis_title='Price')

    return fig, html.H3(f'Predicted Change: {predicted_change:.2f}% ({signal})'), html.H3(f'Sentiment: {sentiment_label} ({sentiment_val:.2f})'), html.H3('Risk: TBD'), html.H3(f'Expected Gain: TBD')

if __name__ == '__main__':
    app.run_server(debug=True)
