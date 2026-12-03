FROM python:3.12.10-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/quantcal-matplotlib
WORKDIR /app
COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.lock && python -m pip check
COPY src/ ./src/
RUN mkdir /results && chown 10001:10001 /results
USER 10001:10001
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["benchmark", "--output", "/results"]
