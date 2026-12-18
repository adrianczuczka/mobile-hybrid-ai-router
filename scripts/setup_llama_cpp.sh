#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN_FILE="${ROOT_DIR}/android/third_party/llama_cpp_pin.env"
TARGET_DIR="${1:-${ROOT_DIR}/android/third_party/llama.cpp}"

# shellcheck source=/dev/null
source "${PIN_FILE}"

echo "Syncing pinned llama.cpp (${LLAMA_CPP_TAG} @ ${LLAMA_CPP_COMMIT}) into ${TARGET_DIR}..."

if [[ -d "${TARGET_DIR}/.git" ]]; then
  git -C "${TARGET_DIR}" fetch --depth 1 origin "refs/tags/${LLAMA_CPP_TAG}:refs/tags/${LLAMA_CPP_TAG}"
  git -C "${TARGET_DIR}" checkout --force "${LLAMA_CPP_COMMIT}"
else
  mkdir -p "$(dirname "${TARGET_DIR}")"
  git clone --depth 1 --branch "${LLAMA_CPP_TAG}" "${LLAMA_CPP_REPO}" "${TARGET_DIR}"
fi

ACTUAL_COMMIT="$(git -C "${TARGET_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${LLAMA_CPP_COMMIT}" ]]; then
  echo "ERROR: llama.cpp commit mismatch! Expected ${LLAMA_CPP_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 1
fi

echo "Verified llama.cpp checkout at ${LLAMA_CPP_TAG} (${ACTUAL_COMMIT})."
echo "Build Android APK with on-device GGUF JNI support:"
echo "  cd ${ROOT_DIR}/android && ./gradlew :app:installDebug -PenableLlamaJni=true"
