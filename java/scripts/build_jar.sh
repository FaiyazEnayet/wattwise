#!/usr/bin/env bash
set -euo pipefail

# Build a zero-dependency executable JAR for WattWise Java 17 core.
# Usage:
#   bash java/scripts/build_jar.sh [output_jar]
# Default output: dist/wattwise.jar

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_JAR="${1:-${REPO_ROOT}/dist/wattwise.jar}"
OUT_DIR="$(dirname "${OUT_JAR}")"
TMP_DIR="$(mktemp -d)"

cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

CLASSES_DIR="${TMP_DIR}/classes"
SOURCES_FILE="${TMP_DIR}/sources.txt"
MANIFEST_FILE="${TMP_DIR}/MANIFEST.MF"

mkdir -p "${CLASSES_DIR}" "${OUT_DIR}"

find "${REPO_ROOT}/java/src/main/java" -name '*.java' | sort > "${SOURCES_FILE}"
if [[ ! -s "${SOURCES_FILE}" ]]; then
  echo "No Java source files found under ${REPO_ROOT}/java/src/main/java" >&2
  exit 1
fi

javac --release 17 -encoding UTF-8 -d "${CLASSES_DIR}" "@${SOURCES_FILE}"

cat << 'MANIFEST' > "${MANIFEST_FILE}"
Manifest-Version: 1.0
Main-Class: com.wattwise.cli.WattWiseCli
Implementation-Title: WattWise Core
Implementation-Version: 1.3.0
MANIFEST

jar --create --file "${OUT_JAR}" --manifest "${MANIFEST_FILE}" -C "${CLASSES_DIR}" .
echo "Built ${OUT_JAR}"
