//! The contract's integration suites, as one test binary.
//!
//! The arithmetic of each module is unit-tested beside it in `src/`. These
//! check it against what ImageJ does with the same input, from goldens ImageJ
//! wrote, committed in `tests/imagej/` with the program that wrote them.
//!
//! Run one suite with `cargo test -p fasttiff-plugin-api --test it <module>::`.

mod imagej;
