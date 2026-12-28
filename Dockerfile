FROM python:3.15-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make
WORKDIR /app
COPY requirements.txt Makefile ./
COPY kb/vs.c kb/kernels.c kb/
RUN python -m venv /venv && /venv/bin/pip install --no-cache-dir -r requirements.txt
# No -march=native: the image must run on another machine than the one that built it.
RUN make build/libvs.dylib build/libmavka.dylib CFLAGS="-O3 -fPIC -Wall -Wno-misleading-indentation"
COPY . .
RUN chmod -R a+rX .

FROM python:3.15-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH=/venv/bin:$PATH \
    MAVKA_DATA=/data MAVKA_STATE=/state MAVKA_HOST=0.0.0.0 MAVKA_PORT=8080
RUN useradd --uid 10001 --no-create-home mavka && install -d -o mavka -g mavka /data /state
WORKDIR /app
COPY --from=build /venv /venv
COPY --from=build /app .
USER mavka
EXPOSE 8080
CMD ["python", "-I", "serve/api.py"]
