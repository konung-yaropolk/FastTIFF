#!/usr/bin/env bash
# Write the AUR binary recipe from the exact Arch package attached to the release.
set -euo pipefail
tag=${1:?expected a release tag}
archive=${2:?expected the built Arch package}
metadata=$(bsdtar -xOf "$archive" .PKGINFO)
field() { awk -F ' = ' -v key="$1" '$1 == key {print $2}' <<< "$metadata"; }

version=${tag#v}
pkgver_rel=$(field pkgver)
pkgrel=${pkgver_rel##*-}
if [[ $(field pkgname) != fasttiff || $(field arch) != x86_64 ||
      ! $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ || ! $pkgrel =~ ^[1-9][0-9]*([.][0-9]+)?$ ||
      $pkgver_rel != "$version-$pkgrel" ]]; then
    echo "Expected the fasttiff x86_64 package for release $tag" >&2
    exit 1
fi
checksum=$(sha256sum < "$archive")
mapfile -t deps < <(field depend)

cat <<EOF
# Maintainer: konung_yaropolk <yaro.andrianov@gmail.com>
# SPDX-License-Identifier: 0BSD
pkgname=fasttiff-bin
pkgver=$version
pkgrel=$pkgrel
pkgdesc="Multi-frame TIFF viewer with ImageJ-compatible GPU rendering (precompiled)"
arch=('x86_64')
url="https://github.com/konung-yaropolk/FastTIFF"
license=('GPL-3.0-only')
provides=("fasttiff=\$pkgver")
conflicts=('fasttiff')
EOF
printf 'depends=('
printf ' %q' "${deps[@]}"
printf ' )\n'
cat <<EOF
options=('!strip' '!debug')
_archive="fasttiff-\$pkgver-\$pkgrel-x86_64.pkg.tar.zst"
source=("\$_archive::\$url/releases/download/$tag/FastTIFF-x86_64.pkg.tar.zst")
sha256sums=('${checksum%% *}')
noextract=("\$_archive")
EOF

cat <<'EOF'

package() {
    bsdtar -xpf "$srcdir/$_archive" -C "$pkgdir" usr/
}
EOF
