FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/quantcal-matplotlib
WORKDIR /app
COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --no-compile --only-binary=:all: -r requirements.lock && python -m pip check
COPY src/ ./src/
RUN mkdir /results && chown 10001:10001 /results
USER 10001:10001
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["benchmark", "--output", "/results"]
