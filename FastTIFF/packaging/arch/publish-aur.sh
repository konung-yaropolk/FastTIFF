#!/usr/bin/env bash
# Run in a fresh clone of the selected AUR repository.
set -euo pipefail
tag=${1:?expected a release tag}
files=${2:?expected the downloaded release files}
pkgbase=${3:-fasttiff}
case "$pkgbase" in
    fasttiff|fasttiff-bin) ;;
    *) echo "Unsupported AUR package: $pkgbase" >&2; exit 1 ;;
esac
suffix=${pkgbase#fasttiff}

# Read makepkg metadata as data. The publishing job only needs the files
# produced by the build and never needs to execute the PKGBUILD.
package_version() {
    awk -v expected="$pkgbase" '
        $1 == "pkgbase" { base = $3 }
        $1 == "epoch"   { epoch = $3 }
        $1 == "pkgver"  { version = $3 }
        $1 == "pkgrel"  { release = $3 }
        END {
            if (base != expected || !length(version) || !length(release)) exit 1
            print (epoch ? epoch ":" : "") version "-" release
        }
    ' "$1"
}

incoming=$(package_version "$files/SRCINFO$suffix")
pkgver=$(awk '$1 == "pkgver" {print $3}' "$files/SRCINFO$suffix")
if [[ ${tag#v} != "$pkgver" ]]; then
    echo "Release $tag and SRCINFO version $pkgver disagree" >&2
    exit 1
fi

if git rev-parse --verify --quiet HEAD >/dev/null; then
    current=$(package_version .SRCINFO)
    order=$(vercmp "$incoming" "$current")
    if (( order < 0 )); then
        echo "AUR already has $current; skipping older release $incoming."
        exit 0
    fi
fi

install -m644 "$files/PKGBUILD$suffix" PKGBUILD
install -m644 "$files/SRCINFO$suffix" .SRCINFO
install -m644 "$files/PKGBUILD-LICENSE" LICENSE
git add -- PKGBUILD .SRCINFO LICENSE
if git diff --cached --quiet; then
    echo "AUR already contains the files for $incoming."
    exit 0
fi
if [[ ${order:-1} == 0 ]]; then
    echo "Packaging changed at the same version ($incoming); increase pkgrel before publishing." >&2
    exit 1
fi

git -c user.name='FastTIFF release workflow' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
    commit -m "Package $pkgbase $incoming"
git push origin HEAD:refs/heads/master
