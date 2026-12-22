#!/usr/bin/env bash
# The CI checks, defined once. Each CI job calls this script with the names
# of the steps it runs, so the commands live here and nowhere else; run it
# locally to get the same checks, one after another, in this checkout.
#
#   scripts/ci-local.sh            every job CI runs on every push
#   scripts/ci-local.sh --quick    skip the slow ones (web bundle, oir package)
#   scripts/ci-local.sh --fuzz     also the fuzz jobs (needs nightly + cargo-fuzz)
#   scripts/ci-local.sh --miri     also Miri on the plugin ABI (needs nightly + miri)
#   scripts/ci-local.sh --list     print the step names and stop
#   scripts/ci-local.sh lockfiles  check all tracked Cargo.lock files
#   scripts/ci-local.sh --sync-lockfiles  refresh them offline and stop
#   scripts/ci-local.sh NAME...    only the steps named (see --list)
#
# Local builds sync tracked lockfiles first. Commit changed locks with the
# manifests. Naming the lockfiles check explicitly keeps the run strict.
#
# Runs from Git Bash on Windows, and on Linux and macOS. Every step runs even
# when an earlier one fails; each one's output goes to target/ci-local/<step>.log
# and the end prints a table and exits non-zero if anything failed.
# After workspace-tests passes, the script repeats it just before the summary.
# workspace-tests-warm measures wall time with the Cargo build cache populated,
# including Cargo startup, test harnesses and doctests.
#
# Under CI (`CI` set, as GitHub sets it) each step's output is streamed in a
# folded group instead of only going to its log.
#
# What stays in the workflows is what is not a check: installing toolchains,
# caches, the Linux job's system packages. The `ci-coverage` step fails if a
# step here is not named by any workflow, so a check cannot be added here and
# silently run only on one machine. `cargo package` gets
# `--allow-dirty` locally so the script can be run on uncommitted work, and
# not in CI, where a file an earlier step dirtied should fail it. Steps marked
# `explicit` only run when named, since they need a particular host (the macOS
# Intel cross-check needs the Apple SDK).

set -u
# This script, by a path that still holds after the `cd` below: run by a
# relative path from another directory, "$0" is relative to where it was
# started, not to the repository root.
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
LOGS="$ROOT/target/ci-local"
mkdir -p "$LOGS"

# The example, benchmark and fuzz harness resolve separately from the root.
# Resolve each graph without compiling or upgrading packages already locked.
lockfiles() {
    local locks lock manifest failed=0
    locks=$(git ls-files -- '*Cargo.lock') || return 1
    [ -n "$locks" ] || { echo "No tracked Cargo.lock files found"; return 1; }
    while IFS= read -r lock; do
        manifest="${lock%Cargo.lock}Cargo.toml"
        echo "$lock"
        cargo tree "$@" --manifest-path "$manifest" --depth 0 >/dev/null || failed=1
    done <<< "$locks"
    if [ "$failed" -ne 0 ] && [ "${1:-}" = --locked ]; then
        echo "For stale locks, run bash scripts/ci-local.sh --sync-lockfiles and commit the lockfile changes with the manifests."
    fi
    return "$failed"
}

if [ "$#" -eq 1 ] && [ "$1" = --sync-lockfiles ]; then
    lockfiles --offline || exit 1
    lockfiles --offline --locked || exit 1
    git diff --stat -- '*Cargo.lock'
    exit $?
fi

QUICK=0
FUZZ=0
MIRI=0
ONLY=()
LIST=0
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=1 ;;
        --fuzz) FUZZ=1 ;;
        --miri) MIRI=1 ;;
        --list) LIST=1 ;;
        -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$SELF" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option: $arg" >&2; exit 2 ;;
        *) ONLY+=("$arg") ;;
    esac
done

# A misspelled name would otherwise just not run, which a CI job naming a
# second, real step would never notice.
for n in ${ONLY[@]+"${ONLY[@]}"}; do
    grep -qE "^step $n( |\$)" "$SELF" || { echo "no step named '$n' (see --list)" >&2; exit 2; }
done

# Keep inspection commands read-only. CI must test the committed locks.
should_sync_lockfiles() {
    [ -z "${CI:-}" ] && [ "$LIST" -eq 0 ] || return 1
    [ ${#ONLY[@]} -eq 0 ] && return 0
    local name build=0
    for name in "${ONLY[@]}"; do
        case "$name" in
            lockfiles) return 1 ;;
            ci-coverage|pinned-paths|doc-paths|fmt|wasm-target) ;;
            *) build=1 ;;
        esac
    done
    [ "$build" -eq 1 ]
}

if should_sync_lockfiles; then
    echo "Synchronizing Cargo lockfiles..."
    lockfiles || exit 1
    if ! git diff --quiet -- '*Cargo.lock'; then
        echo "Review and commit these lockfile changes with the manifests:"
        git diff --stat -- '*Cargo.lock'
    fi
fi

NAMES=()
RESULTS=()
TIMES=()
FAILED=0
workspace_tests_passed=0
workspace_tests=(cargo test --locked --workspace)

wanted() {
    [ ${#ONLY[@]} -eq 0 ] && return 0
    local n
    for n in "${ONLY[@]}"; do [ "$n" = "$1" ] && return 0; done
    return 1
}

# step NAME [slow|fuzz|miri|explicit] -- COMMAND...
step() {
    local name=$1; shift
    local kind=normal
    case "$1" in slow | fuzz | miri | explicit) kind=$1; shift ;; esac
    [ "$1" = -- ] && shift
    if [ $LIST -eq 1 ]; then printf '  %-22s %s\n' "$name" "$*"; return; fi
    wanted "$name" || return
    if [ ${#ONLY[@]} -eq 0 ]; then
        [ "$kind" = slow ] && [ $QUICK -eq 1 ] && return
        [ "$kind" = fuzz ] && [ $FUZZ -eq 0 ] && return
        [ "$kind" = miri ] && [ $MIRI -eq 0 ] && return
        [ "$kind" = explicit ] && return
    fi
    run_step "$name" "$@"
}

run_step() {
    local name=$1; shift
    local log="$LOGS/$name.log"
    local start=$SECONDS rc
    if [ -n "${CI:-}" ]; then
        # In CI, where nobody reads the log files: the output in full, folded
        # under the step's name, and still kept in the log.
        echo "::group::$name"
        (cd "$ROOT" && "$@") 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
        echo "::endgroup::"
        printf '%-22s ... ' "$name"
    else
        printf '%-22s ... ' "$name"
        (cd "$ROOT" && "$@") >"$log" 2>&1
        rc=$?
    fi
    if [ "$rc" -eq 0 ]; then
        if [ "$name" = workspace-tests ]; then workspace_tests_passed=1; fi
        RESULTS+=(PASS)
        echo "pass ($((SECONDS - start))s)"
    else
        RESULTS+=(FAIL)
        FAILED=1
        echo "FAIL ($((SECONDS - start))s) — see $log"
        tail -n 15 "$log" | sed 's/^/    /'
    fi
    NAMES+=("$name")
    TIMES+=($((SECONDS - start)))
}

# A path dependency that also carries `version` is a requirement against the
# crate next door, so bumping that crate breaks this one, and the resolver
# reports it as a missing candidate. Only a crate that is published needs the
# field: crates.io wants every dependency of a published crate published too,
# with a version. The published ones are those publish-lib.yml publishes, so a
# pin anywhere else fails here. `.claude` holds agents' worktrees: copies of
# this tree at other commits, which are not this checkout's manifests.
no_pinned_paths() {
    local published file name bad=0
    published=$(sed -n 's/.*cargo publish -p \([a-z0-9_-]*\).*/\1/p' .github/workflows/publish-lib.yml)
    for file in $(grep -rlE '^[a-zA-Z0-9_-]+ *= *\{.*(path.*version|version.*path) *=' \
                      --include=Cargo.toml --exclude-dir=target --exclude-dir=.git \
                      --exclude-dir=.claude .); do
        name=$(sed -n 's/^name = "\(.*\)"/\1/p' "$file" | head -n 1)
        if ! printf '%s\n' $published | grep -qx "$name"; then
            grep -nE '^[a-zA-Z0-9_-]+ *= *\{.*(path.*version|version.*path) *=' "$file" | sed "s|^|$file:|"
            bad=1
        fi
    done
    if [ $bad -ne 0 ]; then
        echo "A path dependency above also pins a version, in a crate that is not published"
        echo "(publish-lib.yml); drop the 'version' field."
        return 1
    fi
}

in_dir() { local d=$1; shift; (cd "$d" && "$@"); }

# The libraries, all features on, built with the oldest Rust they claim. The
# number and the crate list both come from the manifests: `rust-version` in the
# root `[workspace.package]`, and every member that inherits it.
msrv() {
    local v crates=()
    v=$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
    [ -n "$v" ] || { echo "no rust-version in the root Cargo.toml"; return 1; }
    for m in $(grep -l '^rust-version.workspace = true' */Cargo.toml); do
        crates+=(-p "$(sed -n 's/^name = "\(.*\)"/\1/p' "$m" | head -n 1)")
    done
    echo "Rust $v: ${crates[*]}"
    rustup toolchain install "$v" --profile minimal --no-self-update &&
    cargo "+$v" check --locked "${crates[@]}" --all-features
}

# Every step is named by some workflow. The workflows call this script by step
# name, so a step no workflow names would run only on whoever's machine runs
# the whole list.
every_step_in_ci() {
    local n missing=0
    for n in $(bash "$SELF" --list | sed -n 's/^  \([a-z0-9-]*\) .*/\1/p'); do
        grep -qE "^[[:space:]]*run: bash scripts/ci-local\.sh( [a-z0-9-]+)* $n( |\$)" .github/workflows/*.yml .github/actions/*/action.yml ||
            { echo "no workflow runs the step '$n'"; missing=1; }
    done
    return $missing
}

# Comments and docs that name a file this repository does not have; see the
# script for what counts. `python3` where there is one, which on Windows can
# be a store alias that only prints an advert, so `python` there.
doc_paths() {
    local py=python3
    case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) py=python ;; esac
    "$py" scripts/check-doc-paths.py
}

# `cargo package`, as a release would: in CI on the clean checkout, locally
# with `--allow-dirty` so it can be run on uncommitted work. Several `-p` at
# once package together, so a crate whose dependency is not on crates.io yet
# is verified against the one beside it.
#
# Locally, each run starts clean. Cargo takes a crate from a registry, which
# the overlay that packaging builds is, as unchanging for its version: once
# `image-registration-support 0.1.0` has been extracted and built there, a
# later run verifies the others against that old build, not the edited one.
# So the target directory is a fresh one, and the overlay's extractions of the
# crates being packaged (and nothing else of cargo's cache) are removed first.
package() {
    if [ -n "${CI:-}" ]; then
        cargo package --locked "$@"
        return
    fi
    local arg want=0 home="${CARGO_HOME:-$HOME/.cargo}"
    for arg in "$@"; do
        if [ $want -eq 1 ]; then
            rm -rf "$home"/registry/src/-*/"$arg"-[0-9]*
            want=0
        fi
        [ "$arg" = -p ] && want=1
    done
    rm -rf "$ROOT/target/package-check"
    CARGO_TARGET_DIR="$ROOT/target/package-check" cargo package --locked --allow-dirty "$@"
}

# The example plugin is outside the workspace, so `cargo fmt --all` and the
# workspace clippy runs never see it.
example_lint() {
    cargo fmt --manifest-path plugins/example/Cargo.toml --check &&
    cargo clippy --locked --manifest-path plugins/example/Cargo.toml --all-targets -- -D warnings
}

# The three clippy runs. A lint only sees the code its features compile: the
# default build leaves out the glow renderer, the C APIs and the GPU
# registration paths. Every crate but the app goes in the second
# run with all its features; the app's two renderers exclude each other, so it
# gets the other one in a third.
clippy_all() {
    cargo clippy --locked --workspace --all-targets -- -D warnings &&
    cargo clippy --locked --workspace --exclude FastTIFF --all-features --all-targets -- -D warnings &&
    cargo clippy --locked -p FastTIFF --no-default-features --features renderer-glow,builtin-plugins --all-targets -- -D warnings
}

web_bundle() {
    cargo fetch --locked --target wasm32-unknown-unknown &&
    in_dir FastTIFF-web wasm-pack build --target web --out-dir pkg --release -- --locked
}

# On Windows a fuzz binary links MSVC's AddressSanitizer runtime, a DLL that
# sits beside the compiler in VC\Tools\MSVC\<version>\bin\Hostx64\x64, and it
# exits at once with STATUS_DLL_NOT_FOUND where that directory is not on PATH:
# a Developer prompt has it there, Git Bash does not. So where the DLL is not
# found on PATH, this puts the directory a Developer prompt would in front:
# vswhere, which every Visual Studio installer since 2017 puts in one fixed
# place (ASan came with VS 2019), names the newest install with the C++
# tools, and that install names its default tools version. Elsewhere it does
# nothing, and it only changes the PATH of this step's subshell.
asan_runtime_on_path() {
    case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) ;; *) return 0 ;; esac
    local dll=clang_rt.asan_dynamic-x86_64.dll dir pf86 vswhere="" vs="" ver
    while IFS= read -r dir; do
        [ -n "$dir" ] && [ -f "$dir/$dll" ] && return 0
    done <<<"${PATH//:/$'\n'}"
    pf86=$(printenv 'ProgramFiles(x86)')
    [ -n "$pf86" ] && vswhere="$(cygpath -u "$pf86")/Microsoft Visual Studio/Installer/vswhere.exe"
    [ -n "$vswhere" ] && [ -x "$vswhere" ] &&
        vs=$("$vswhere" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 \
                 -property installationPath | tr -d '\r')
    dir=""
    if [ -n "$vs" ]; then
        vs=$(cygpath -u "$vs")
        ver="$vs/VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"
        [ -f "$ver" ] && dir="$vs/VC/Tools/MSVC/$(tr -d '\r\n' <"$ver")/bin/Hostx64/x64"
    fi
    if [ -n "$dir" ] && [ -f "$dir/$dll" ]; then
        echo "ASan runtime added to PATH: $dir"
        PATH="$dir:$PATH"
    else
        echo "$dll is not on PATH, and vswhere found no Visual Studio install with it;"
        echo "the fuzz binary will not start (see fast-tiff-lib/fuzz/README.md)."
    fi
}

fuzz() {
    local target=$1 seconds=$2
    asan_runtime_on_path
    mkdir -p "fast-tiff-lib/fuzz/corpus/$target"
    cargo +nightly fetch --locked --manifest-path fast-tiff-lib/fuzz/Cargo.toml || return
    in_dir fast-tiff-lib cargo +nightly fuzz run "$target" "fuzz/corpus/$target" fuzz/seeds -- \
        -max_total_time="$seconds" -rss_limit_mb=2048 -malloc_limit_mb=512
}

# The unsafe code on both sides of the plugin C ABI, under Miri: the
# contract's own helpers (fasttiff-plugin-abi), the SDK that builds and reads
# its tables for a plugin (fasttiff-plugin), and the host's side, which loads a
# library and answers its callbacks (fast-tiff-viewer's plugins::library; its
# tests call plugins built in the test itself, with no library file). Every
# table carries its size and grows only by appending, and a side that reads
# past the end of a smaller one passes every ordinary test, reading whatever
# lies next to it. Miri is what fails it, and its leak check is on for all
# three.
#
# `cargo miri setup` comes first. It builds Miri's standard library if that is
# not built yet, adding the rust-src component it is built from if the
# toolchain lacks it. A test run would stop to ask before adding it, with the
# question in this step's log and the step seemingly hung; setup does not ask.
#
# A filter that matches nothing passes with nothing run, which is what a
# renamed module would quietly do, so it has to have run something. The run's
# output goes through tee rather than into a variable, so CI shows it as it
# comes.
#
# It needs nightly with its miri component, which the workflow installs (with
# rust-src), as it does the fuzz jobs' nightly; so locally it runs only with
# --miri or by name. The nightly is `nightly` unless MIRI_TOOLCHAIN names
# another: the workflow's `miri` job sets it to the dated nightly it pins and
# installs, so CI's Miri changes only when that line does. Set it to the same
# to run what CI runs.
MIRI_TOOLCHAIN=${MIRI_TOOLCHAIN:-nightly}
plugin_abi_miri() {
    cargo "+$MIRI_TOOLCHAIN" miri setup || return
    cargo "+$MIRI_TOOLCHAIN" miri test -p fasttiff-plugin-abi -p fasttiff-plugin --lib || return
    local seen="$LOGS/plugin-abi-miri-host.txt" rc
    cargo "+$MIRI_TOOLCHAIN" miri test -p fast-tiff-viewer --lib plugins::library 2>&1 | tee "$seen"
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || return "$rc"
    grep -qE '^test result: ok\. [1-9]' "$seen" ||
        { echo "no test of plugins::library ran"; return 1; }
}

[ $LIST -eq 1 ] && echo "Steps (slow ones are skipped by --quick, fuzz ones need --fuzz, miri ones --miri, explicit ones need naming):"

step ci-coverage         -- every_step_in_ci
step lockfiles           -- lockfiles --locked
step pinned-paths        -- no_pinned_paths
step doc-paths           -- doc_paths
step example-build       -- cargo build --locked --manifest-path plugins/example/Cargo.toml
step example-test        -- cargo test --locked --manifest-path plugins/example/Cargo.toml
step example-lint        -- example_lint
step workspace-tests     -- "${workspace_tests[@]}"
step capi-tests          -- cargo test --locked -p fast-tiff-lib -p oir-reader -p suite2p-registration -p turboreg-registration --features fast-tiff-lib/capi,oir-reader/capi,suite2p-registration/capi,suite2p-registration/gpu,turboreg-registration/capi,turboreg-registration/gpu
step wgpu-build          -- cargo build --locked -p FastTIFF --no-default-features --features renderer-wgpu,builtin-plugins
step glow-build          -- cargo build --locked -p FastTIFF --no-default-features --features renderer-glow,builtin-plugins
step glow-tests          -- cargo test --locked --workspace --no-default-features --features FastTIFF/renderer-glow,FastTIFF/builtin-plugins
step lib-no-default      -- cargo test --locked -p fast-tiff-lib --no-default-features --features capi
step msrv                -- msrv
step wasm-target         -- rustup target add wasm32-unknown-unknown
step lib-wasm            -- cargo check --locked -p fast-tiff-lib --target wasm32-unknown-unknown --no-default-features
step viewer-wasm         -- cargo check --locked -p fast-tiff-viewer --target wasm32-unknown-unknown --no-default-features
step plugins-wasm        -- cargo check --locked -p fasttiff-builtin-plugins --target wasm32-unknown-unknown --no-default-features --features builtin-plugins
step oir-no-default      -- env RUSTDOCFLAGS="-D warnings" cargo test --locked -p oir-reader --no-default-features
step oir-wasm            -- cargo check --locked -p oir-reader --target wasm32-unknown-unknown --all-targets
step oir-wasm-no-default -- cargo check --locked -p oir-reader --target wasm32-unknown-unknown --no-default-features
step oir-doc             -- env RUSTDOCFLAGS="-D warnings" cargo doc --locked -p oir-reader --no-deps
step published-package slow -- package -p fast-tiff-c-api-support -p image-registration-support -p fast-tiff-lib -p oir-reader -p suite2p-registration -p turboreg-registration
step web-check           -- cargo clippy --locked -p fasttiff-web-egui --target wasm32-unknown-unknown -- -D warnings
step viewer-no-threads   -- cargo test --locked -p fast-tiff-viewer --no-default-features
step plugins-no-threads  -- cargo test --locked -p fasttiff-builtin-plugins --no-default-features --features builtin-plugins
step viewer-no-plugins   -- cargo check --locked -p fast-tiff-viewer -p fasttiff-builtin-plugins --no-default-features
step macos-intel explicit -- env MACOSX_DEPLOYMENT_TARGET=11.0 cargo check --locked --release --target x86_64-apple-darwin -p FastTIFF --no-default-features --features renderer-wgpu,builtin-plugins
step web-bundle slow     -- web_bundle
step fmt                 -- cargo fmt --all --check
step clippy              -- clippy_all
step fuzz-open fuzz      -- fuzz tiff_open 120
step fuzz-decode fuzz    -- fuzz tiff_decode 180
step plugin-abi-miri miri -- plugin_abi_miri

[ $LIST -eq 1 ] && exit 0

if [ "$workspace_tests_passed" -eq 1 ]; then
    run_step workspace-tests-warm "${workspace_tests[@]}"
    if grep -qE '^[[:space:]]*Compiling ' "$LOGS/workspace-tests-warm.log"; then
        echo "Cargo rebuilt crates during workspace-tests-warm; its time includes compilation."
    fi
fi

echo
echo "Summary (logs in $LOGS):"
total=0
for i in "${!NAMES[@]}"; do
    printf '  %-4s %-22s %5ss\n' "${RESULTS[$i]}" "${NAMES[$i]}" "${TIMES[$i]}"
    total=$((total + TIMES[i]))
done
if [ ${#NAMES[@]} -eq 0 ]; then
    echo "  no step ran (see --list)"
    exit 2
fi
echo "  total ${total}s"
if [ $FAILED -eq 0 ]; then echo "All passed."; else echo "Something failed."; fi
exit $FAILED
