FROM python:3.12-slim

WORKDIR /app
COPY . /app

ENV PYTHONUNBUFFERED=1

# First boot initializes state on synthetic data; mount a volume at /app/state
# and point config.json at real data for production.
CMD ["sh", "-c", "[ -f state/config.json ] || python -m kestrel init; python -m kestrel serve --interval-hours 24"]
