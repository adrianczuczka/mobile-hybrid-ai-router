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

VULKAN_DIR="${ROOT_DIR}/android/third_party/vulkan-headers"
VULKAN_INC_DIR="${VULKAN_DIR}/include"
VULKAN_STAMP="${VULKAN_DIR}/.tag"
if [[ ! -f "${VULKAN_INC_DIR}/vulkan/vulkan.hpp" || ! -f "${VULKAN_STAMP}" || "$(cat "${VULKAN_STAMP}")" != "${VULKAN_HEADERS_TAG}" ]]; then
  echo "Syncing Khronos Vulkan-Headers + Vulkan-Hpp (${VULKAN_HEADERS_TAG}) into ${VULKAN_INC_DIR}..."
  TMP_VK="$(mktemp -d)"
  trap 'rm -rf "${TMP_VK}"' EXIT
  curl -fsSL "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/${VULKAN_HEADERS_TAG}.tar.gz" -o "${TMP_VK}/vk-headers.tar.gz"
  curl -fsSL "https://github.com/KhronosGroup/Vulkan-Hpp/archive/refs/tags/${VULKAN_HEADERS_TAG}.tar.gz" -o "${TMP_VK}/vk-hpp.tar.gz"
  tar -xzf "${TMP_VK}/vk-headers.tar.gz" -C "${TMP_VK}"
  tar -xzf "${TMP_VK}/vk-hpp.tar.gz" -C "${TMP_VK}"
  rm -rf "${VULKAN_INC_DIR}"
  mkdir -p "${VULKAN_INC_DIR}"
  cp -R "${TMP_VK}"/Vulkan-Headers-*/include/vulkan "${VULKAN_INC_DIR}/"
  cp -R "${TMP_VK}"/Vulkan-Headers-*/include/vk_video "${VULKAN_INC_DIR}/"
  cp -R "${TMP_VK}"/Vulkan-Hpp-*/vulkan/* "${VULKAN_INC_DIR}/vulkan/"
  printf '%s\n' "${VULKAN_HEADERS_TAG}" > "${VULKAN_STAMP}"
  rm -rf "${TMP_VK}"
  trap - EXIT
fi

echo "Verified Vulkan C/C++ headers (${VULKAN_HEADERS_TAG}) at ${VULKAN_INC_DIR}."
echo "Build Android APK with on-device GGUF JNI support:"
echo "  cd ${ROOT_DIR}/android && ./gradlew :app:installDebug -PenableLlamaJni=true"
