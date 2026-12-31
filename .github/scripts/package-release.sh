#!/usr/bin/env bash
# Assemble dist/$NAME.tar.gz and its checksum from built binaries and the SBOMs.
#
# Environment (all required unless noted):
#   NAME      archive base name, blocks-<version>-<target>
#   VERSION   workspace version
#   TARGET    Rust target triple
#   BIN_DIR   directory holding blocksd, blocks-mcp and blocks
#   SIGNED    "true" only when the macOS binaries were really code-signed (default false)
#   NOTARISED "true" only when Apple accepted the notarisation (default false)
# Expects dist/sbom/{blocksd,blocks-mcp,blocks}.cdx.json and dist/$NAME.cdx.json to exist.
set -euo pipefail

: "${NAME:?}" "${VERSION:?}" "${TARGET:?}" "${BIN_DIR:?}"
SIGNED="${SIGNED:-false}"
NOTARISED="${NOTARISED:-false}"
os="$(uname -s)"

rm -rf "dist/$NAME"
mkdir -p "dist/$NAME/docs" "dist/$NAME/sbom"
cp "$BIN_DIR/blocksd" "$BIN_DIR/blocks-mcp" "$BIN_DIR/blocks" "dist/$NAME/"
cp LICENSE README.md "dist/$NAME/"
cp docs/operations.md "dist/$NAME/docs/"
cp -R schemas "dist/$NAME/schemas"
for bin in blocksd blocks-mcp blocks; do
  test -s "dist/sbom/$bin.cdx.json" || { echo "missing SBOM for $bin" >&2; exit 1; }
  cp "dist/sbom/$bin.cdx.json" "dist/$NAME/sbom/"
done
test -s "dist/$NAME.cdx.json" || { echo "missing merged SBOM dist/$NAME.cdx.json" >&2; exit 1; }
cp "dist/$NAME.cdx.json" "dist/$NAME/sbom/blocks.cdx.json"

if [ "$os" = "Darwin" ]; then
  if [ "$SIGNED" = "true" ]; then
    codesign_state="Developer ID signed (hardened runtime)"
  else
    codesign_state="unsigned"
  fi
  if [ "$NOTARISED" = "true" ]; then
    notary_state="notarised by Apple (ticket not stapled: bare executables cannot be stapled)"
  else
    notary_state="not notarised"
  fi
else
  codesign_state="not applicable (Linux binaries carry no embedded signature)"
  notary_state="not applicable"
fi

{
  echo "name: $NAME"
  echo "version: $VERSION"
  echo "target: $TARGET"
  echo "commit: ${GITHUB_SHA:-unknown (local build)}"
  echo "ref: ${GITHUB_REF:-unknown (local build)}"
  echo "rustc: $(rustc --version)"
  echo "code signature: $codesign_state"
  echo "notarisation: $notary_state"
  echo "binary sha256:"
  (cd "dist/$NAME" && shasum -a 256 blocksd blocks-mcp blocks | sed 's/^/  /')
} > "dist/$NAME/BUILD-INFO.txt"
cat "dist/$NAME/BUILD-INFO.txt"

tar -C dist -czf "dist/$NAME.tar.gz" "$NAME"
(cd dist && shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256")

# Check the result instead of assuming it: the checksum verifies the archive, and the archive
# unpacks to a binary that runs, with the SBOM inside.
(cd dist && shasum -a 256 -c "$NAME.tar.gz.sha256")
unpack="$(mktemp -d)"
trap 'rm -rf "$unpack"' EXIT
tar -C "$unpack" -xzf "dist/$NAME.tar.gz"
"$unpack/$NAME/blocks" --help > /dev/null 2>&1
test -s "$unpack/$NAME/sbom/blocks.cdx.json"
test -s "$unpack/$NAME/BUILD-INFO.txt"
echo "packaged dist/$NAME.tar.gz"
