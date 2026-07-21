dockerfile_template = """
```Dockerfile
FROM ubuntu:{ubuntu_version}

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# Keep network setup explicit and deterministic. Use HTTP because bare Ubuntu
# images may not have CA certificates before the first apt-get update.
RUN set -eux; \
    . /etc/os-release; \
    codename="${{VERSION_CODENAME:-${{UBUNTU_CODENAME:-}}}}"; \
    test -n "${{codename}}"; \
    arch="$(dpkg --print-architecture)"; \
    case "${{arch}}" in \
        amd64|i386) \
            mirror="http://archive.ubuntu.com/ubuntu"; \
            security_mirror="http://security.ubuntu.com/ubuntu" ;; \
        arm64|armhf|ppc64el|riscv64|s390x) \
            mirror="http://ports.ubuntu.com/ubuntu-ports"; \
            security_mirror="${{mirror}}" ;; \
        *) \
            echo "Unsupported architecture: ${{arch}}" >&2; exit 1 ;; \
    esac; \
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
        printf 'Types: deb\\nURIs: %s\\nSuites: %s %s-updates %s-backports\\nComponents: main restricted universe multiverse\\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\\n\\nTypes: deb\\nURIs: %s\\nSuites: %s-security\\nComponents: main restricted universe multiverse\\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\\n' \
            "${{mirror}}" "${{codename}}" "${{codename}}" "${{codename}}" \
            "${{security_mirror}}" "${{codename}}" \
            > /etc/apt/sources.list.d/ubuntu.sources; \
    else \
        printf 'deb %s %s main restricted universe multiverse\\ndeb %s %s-updates main restricted universe multiverse\\ndeb %s %s-backports main restricted universe multiverse\\ndeb %s %s-security main restricted universe multiverse\\n' \
            "${{mirror}}" "${{codename}}" \
            "${{mirror}}" "${{codename}}" \
            "${{mirror}}" "${{codename}}" \
            "${{security_mirror}}" "${{codename}}" \
            > /etc/apt/sources.list; \
    fi; \
    rm -rf /var/lib/apt/lists/*; \
    apt-get -o Acquire::Retries=3 update; \
    ln -snf /usr/share/zoneinfo/$TZ /etc/localtime; \
    echo $TZ > /etc/timezone

# Install common build prerequisites in grouped layers to improve cache reuse.
RUN apt-get -o Acquire::Retries=3 update \
 && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    git \
    curl \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN apt-get -o Acquire::Retries=3 update \
 && apt-get install -y --no-install-recommends \
    cmake \
    ninja-build \
    libboost-test-dev \
    libgtest-dev \
    libgmock-dev \
 && rm -rf /var/lib/apt/lists/*

# Install project-specific dependencies as needed. Group related packages and
# keep apt-get update/install in the same RUN step.
RUN apt-get -o Acquire::Retries=3 update \
 && apt-get install -y --no-install-recommends \
    {dependency1} \
    {dependency2} \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /home

# Put the repository and patches into the image.
COPY ./{project_name} /home/{project_name}
COPY ./fix.patch /home/fix.patch
COPY ./test.patch /home/test.patch

# Write the required scripts.
RUN printf '...compile script...' > /home/compile.sh
RUN printf '...baseline build/test script...' > /home/build_run.sh
RUN printf '...reproduction script that applies /home/test.patch...' > /home/test_run.sh
RUN printf '...verification script that applies /home/fix.patch and /home/test.patch...' > /home/fix_run.sh

RUN chmod +x /home/compile.sh
RUN chmod +x /home/build_run.sh
RUN chmod +x /home/test_run.sh
RUN chmod +x /home/fix_run.sh

# Only verify that the clean baseline environment compiles during image build.
RUN /home/compile.sh
```
"""
