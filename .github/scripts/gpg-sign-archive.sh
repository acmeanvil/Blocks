#!/usr/bin/env bash
# Write a detached, armoured GPG signature dist/$NAME.tar.gz.asc and verify it.
#
# Environment:
#   NAME             archive base name (dist/$NAME.tar.gz must exist)
#   GPG_PRIVATE_KEY  armoured private key (required; the caller only runs this when it is set)
#   GPG_PASSPHRASE   passphrase of that key (optional; empty for an unprotected key)
# Outputs `signed=true` and `fingerprint=<fpr>` to $GITHUB_OUTPUT when that file is set.
set -euo pipefail

: "${NAME:?}" "${GPG_PRIVATE_KEY:?GPG_PRIVATE_KEY is empty; refusing to pretend to sign}"
archive="dist/$NAME.tar.gz"
test -s "$archive"

GNUPGHOME="$(mktemp -d)"
export GNUPGHOME
chmod 700 "$GNUPGHOME"
trap 'gpgconf --kill gpg-agent > /dev/null 2>&1 || true; rm -rf "$GNUPGHOME"' EXIT

printf '%s\n' "$GPG_PRIVATE_KEY" | gpg --batch --quiet --import
fingerprint="$(gpg --batch --list-secret-keys --with-colons | awk -F: '$1 == "fpr" { print $10; exit }')"
test -n "$fingerprint" || { echo "the imported key has no secret part" >&2; exit 1; }

gpg --batch --yes --pinentry-mode loopback --passphrase "${GPG_PASSPHRASE:-}" \
  --local-user "$fingerprint" --armor --detach-sign --output "$archive.asc" "$archive"
# Verify what was just written before calling the archive signed.
gpg --batch --verify "$archive.asc" "$archive"

if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "signed=true" >> "$GITHUB_OUTPUT"
  echo "fingerprint=$fingerprint" >> "$GITHUB_OUTPUT"
fi
echo "signed $archive with $fingerprint"
