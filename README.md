# effempeg

Rust bindings and wrappers for a pinned FFmpeg build, derived from
[rust-ffmpeg-sys](https://github.com/zmwangx/rust-ffmpeg-sys) and
[rust-ffmpeg](https://github.com/zmwangx/rust-ffmpeg).

## Testing a build

The native build workflow runs on branch pushes that change build inputs.
It has read-only repository access. Each successful job uploads a separate
artifact named `<configuration>-<target>` with bindings, headers, shared
libraries and their SHA-256 checksums.

To test a candidate before publishing, extract the artifact for your target
and set `EFFEMPEG_ASSET_DIR` to the absolute path containing `SHA256SUMS`.
The build script verifies the two files it consumes and never falls back to
other downloads. A fresh consumer build without the override requires an
existing release for its `effempeg-sys` version.

```sh
export EFFEMPEG_ASSET_DIR=/absolute/path/to/standard-aarch64-apple-darwin
cargo test --locked -p effempeg-sys --lib
cargo test --locked -p effempeg --test native
```

## Building FFmpeg

Clone with `git clone --recurse-submodules https://github.com/federico-terzi/effempeg.git`
or run `git submodule update --init` in an existing checkout. Follow
[the workflow](.github/workflows/build-ffmpeg.yml) for the platform toolchain,
configure, build and packaging commands. The macOS deployment target is 12.6
on both Apple Silicon and Intel.

`python configure.py standard <arch>` generates `run_configure.sh`. On Windows
it also applies [the Media Foundation patch](patches/ffmpeg/0001-mf-balance-shutdown.patch)
to the FFmpeg working tree. This leaves an unstaged change inside the submodule.
Repeated builds accept the applied patch. Review it when changing the FFmpeg
pin and retire it when upstream balances shutdown on failed opens.

`standard` is the default configuration. To add another one, extend
`CONFIGURATIONS` in `configure.py`, the Cargo features of both crates,
`get_configuration` in the sys build script and the workflow matrix.
Keep the same configuration name in every location.

## Releasing native assets

1. Bump `effempeg-sys` for any change to the libraries or bindings. The
   wrapper has its own version. Keep the existing `build` release intact
   for historical consumers.
2. Select one successful run at the reviewed commit. Verify its artifact
   digests and each package's `SHA256SUMS`. Test with the consuming app.
   For each configuration and target retain one bindings file, one headers
   ZIP and one shared libraries ZIP. Combine their checksum entries into
   one `SHA256SUMS` at the release root.
3. Create a new tag named `effempeg-sys-v<sys-version>` at the tested commit.
   Stage the complete set on a draft release. Verify uploaded digests before
   publishing it as a prerelease with latest disabled. Never replace a
   published asset or move a tag.
4. Unset `EFFEMPEG_ASSET_DIR`, use a fresh Cargo target directory and repeat
   the tests through the public download path before merging or updating
   the consumer pin. If verification fails, keep the old pin and cut the
   correction under another sys version.
