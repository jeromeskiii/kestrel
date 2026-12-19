FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

ENV PYTHONUNBUFFERED=1

# First boot with no state fetches closed Hyperliquid daily candles and
# initializes a tiny, read-only testnet state; mounted state/ and data/
# volumes are reused on later boots. Any command can be passed after the
# entrypoint.
ENTRYPOINT ["sh", "/app/docker-entrypoint.sh"]
CMD ["python", "-m", "kestrel", "serve", "--state", "state", "--interval-hours", "24"]
