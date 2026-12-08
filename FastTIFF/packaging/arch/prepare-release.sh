#!/usr/bin/env bash
# Run from the repository root with the release tag and an output directory.
set -euo pipefail

tag=${1:?expected the release tag}
dest=${2:?expected the output directory}
version=$(awk -F'"' '/^version = / {print $2; exit}' FastTIFF/Cargo.toml)
if [[ ! $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ || ${tag#v} != "$version" ]]; then
    echo "Release tag $tag does not match a supported FastTIFF version ($version)" >&2
    exit 1
fi

commit=$(git rev-parse --verify "refs/tags/$tag^{commit}")
if [[ $commit != "$(git rev-parse HEAD)" ]]; then
    echo "Check out $tag before preparing its Arch package" >&2
    exit 1
fi

mkdir -p "$dest"
archive="FastTIFF-$version.tar.gz"
git archive --format=tar --prefix="FastTIFF-$version/" "$commit" | gzip -n > "$dest/$archive"
checksum=$(sha256sum < "$dest/$archive")
sed -e "s/@VERSION@/$version/g" -e "s/@TAG@/$tag/g" -e "s/@SHA256@/${checksum%% *}/g" \
    FastTIFF/packaging/arch/PKGBUILD.in > "$dest/PKGBUILD"
cp FastTIFF/packaging/arch/LICENSE "$dest/PKGBUILD-LICENSE"
