FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 libstdc++6 ca-certificates && rm -rf /var/lib/apt/lists/*
