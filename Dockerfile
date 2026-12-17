FROM python:3.12-slim

WORKDIR /app
COPY . /app

ENV PYTHONUNBUFFERED=1

# First boot initializes state on synthetic data; on later boots a missing
# default synthetic data file is regenerated deterministically so a persisted
# state volume survives container recreation. Mount a volume at /app/state
# (and /app/data for other datasets) for production.
CMD ["sh", "-c", "[ -f state/config.json ] || python -m kestrel init; [ -f data/demo.csv ] || python -c \"from kestrel.data import generate_synthetic, save_bars_csv; save_bars_csv(generate_synthetic(2600, seed=42), 'data/demo.csv')\"; python -m kestrel serve --interval-hours 24"]
