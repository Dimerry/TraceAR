# TraceAR (maintained fork)

This repository is the shared TraceAR upstream for
[PhotonCamera-ar-portrait](https://github.com/Dimerry/PhotonCamera-ar-portrait) and
[ar-portrait](https://github.com/Dimerry/ar-portrait). It is a fork of
[CagKebabi/TraceAR](https://github.com/CagKebabi/TraceAR) (MIT), trimmed to the
engine core and the thin platform wrappers that both clients need.

- **Android / native**: `core/tracear-core` is compiled into
  `libtracear.so` through the JNI layer in the PhotonCamera repository.
- **Web**: `core/tracear-core` is compiled to wasm through
  `core/tracear-wasm` and consumed by the TypeScript SDK in
  `packages/tracear`.
- **Server**: ar-portrait compiles markers with the same core version.

The upstream project has been inactive since 2026-08; this fork is the
maintained line. `main` may contain patches that are not upstream. Every
patch carries a `[Photon patch]` comment in the source and an entry in
[CHANGELOG.md](./CHANGELOG.md). See [UPSTREAM.md](./UPSTREAM.md) for the fork
base commit and the merge policy.

## Layout

```text
core/
  tracear-core/    Pure-Rust CV core (detection, tracking, pose, filtering)
  tracear-wasm/    wasm-bindgen wrapper for the browser SDK
packages/
  tracear/         TypeScript/JS SDK built on the wasm wrapper
bench/             Benchmark notes (upstream)
docs/
  ARCHITECTURE.md  Technical design (upstream)
```

## Build and test

Rust core (host tests):

```sh
cd core
cargo test
```

Web SDK (requires Rust, wasm-pack and Node 20+):

```sh
npm install
npm run build:wasm    # core -> packages/tracear/src/wasm
npm run build:sdk     # type-check + dist
```

Android builds happen in the PhotonCamera checkout:
`tools/build-tracear.sh` (see `native/README.md` there).

## Versioning

Releases are tagged `vX.Y.Z-photon.N`. Both clients pin the same tag:

- PhotonCamera records it in `native/TRACEAR_VERSION`.
- ar-portrait records it in `web/tracear/VERSION`.

A tag is only cut after `cargo test` passes and the wasm SDK builds. Release
artifacts (`tracear-sdk-<tag>.tar.gz` plus sha256) are attached to the GitHub
release by CI.

## License

MIT. The original copyright notice is preserved in [LICENSE](./LICENSE).
