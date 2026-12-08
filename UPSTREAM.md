# Upstream relationship

- Upstream repository: <https://github.com/CagKebabi/TraceAR>
- Fork base commit: `36e76944e72c4c60b88bbfa08dabdcc71268f636`
  (upstream `main`, version 0.2.1, 2026-08-29)
- Fork: <https://github.com/Dimerry/TraceAR>

The upstream project has not been updated since 2026-08. This fork keeps the
engine (`core/tracear-core`), the wasm wrapper (`core/tracear-wasm`) and the
TypeScript SDK (`packages/tracear`). Application layers (`apps/`), the landing
page and the upstream deployment workflows were removed so the repository can
serve as a single maintained upstream for Android and Web consumers.

## Patch policy

1. Keep local patches small and self-contained.
2. Mark every local change with a `[Photon patch: ...]` comment in the source.
3. Add a `CHANGELOG.md` entry under the current fork version.
4. Keep pure algorithm changes in `tracear-core`; platform code stays in the
   wasm/JNI wrappers.

## Merging upstream

The fork base is tagged locally as `upstream-0.2.1`. If upstream ever publishes
new commits:

```sh
git remote add upstream https://github.com/CagKebabi/TraceAR.git  # once
git fetch upstream
git merge upstream/main
```

Resolve conflicts in favour of local patches, then re-run `cargo test` and the
wasm build before tagging.

## Downstream consumers

| Consumer | Path | Pinned by |
| --- | --- | --- |
| PhotonCamera (Android) | `native/tracear-core` | `native/TRACEAR_VERSION` |
| ar-portrait (Web) | `web/tracear` | `web/tracear/VERSION` |

Both clients must use the same release tag. The server-side marker compiler in
ar-portrait also builds from the same core version.
