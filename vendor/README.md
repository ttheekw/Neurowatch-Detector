# Analytics library snapshots

`nw-analytics-protocol`, `nw-analytics-sdk` and `nw-service-protocol` contain the
library sources needed to build this daemon without a NeuroWatch checkout. They are
copies of NeuroWatch's crates of the same names at a NeuroWatch commit:
commit `a9a26a30305b57e5bbf73ad7f2c6a50241ba4806`
(https://github.com/ttheekw/Neurowatch/tree/a9a26a30305b57e5bbf73ad7f2c6a50241ba4806/crates).
They use NeuroWatch's Apache-2.0 license.

Only each crate's `Cargo.toml`, library `src/` files and the files those sources embed
(`include_str!`, such as the fixture a built-in test reads) are included; NeuroWatch's
Python bridge executable and its other tests and fixtures are left out. The manifests write out
NeuroWatch's workspace inheritance as explicit package and dependency values; the
library sources are unchanged. `sources.sha256` records them and the manifests, and CI and the release build check it.

To update, copy the crates from a newer NeuroWatch release the same way, review
dependency changes, regenerate `sources.sha256`, and run
`cargo test --workspace --locked`. Keep these snapshots compatible with the
recorder's analytics protocol. `neurowatch.ref` separately pins the upstream
GStreamer packaging scripts used for Linux releases.
