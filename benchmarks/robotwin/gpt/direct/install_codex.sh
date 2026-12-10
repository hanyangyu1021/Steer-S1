#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
DEST="${CODEX_INSTALL_DIR:-${ROOT}/.tools/codex}"
VERSION="${CODEX_VERSION:-rust-v0.154.0}"
ARCHIVE="codex-x86_64-unknown-linux-musl.tar.gz"
URL="https://github.com/openai/codex/releases/download/${VERSION}/${ARCHIVE}"
EXPECTED_SHA256="d7e18b2597ae8f242f5f31ee9e90deef48dbc9edd634d9868fb6435d08c07f02"

if [[ "${VERSION}" != "rust-v0.154.0" ]]; then
    echo "Set the matching CODEX_SHA256 when overriding CODEX_VERSION" >&2
    : "${CODEX_SHA256:?Missing checksum for ${VERSION}}"
    EXPECTED_SHA256="${CODEX_SHA256}"
fi

mkdir -p "${DEST}"
TEMP="$(mktemp -d "${DEST}/.install.XXXXXX")"
trap 'rm -rf "${TEMP}"' EXIT

if ! curl -fL --connect-timeout 20 --max-time 1800 \
    --retry 1 --retry-delay 2 "${URL}" -o "${TEMP}/${ARCHIVE}"; then
    echo "Configured proxy rejected GitHub; retrying the download directly." >&2
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        -u ALL_PROXY -u all_proxy \
        curl -fL --connect-timeout 20 --max-time 1800 \
        --retry 3 --retry-delay 2 "${URL}" -o "${TEMP}/${ARCHIVE}"
fi
printf '%s  %s\n' "${EXPECTED_SHA256}" "${TEMP}/${ARCHIVE}" | sha256sum -c -
tar -xzf "${TEMP}/${ARCHIVE}" -C "${TEMP}"
install -m 0755 "${TEMP}/codex-x86_64-unknown-linux-musl" "${DEST}/codex"
"${DEST}/codex" --version
