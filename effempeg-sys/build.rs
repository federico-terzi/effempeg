extern crate sha2;

use sha2::{Digest, Sha256};
use std::env;
use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::time::Duration;

const RELEASE: &str = concat!("effempeg-sys-v", env!("CARGO_PKG_VERSION"));
const LIBRARIES: &[(&str, u32)] = &[
    ("avcodec", 61),
    ("avdevice", 61),
    ("avfilter", 10),
    ("avformat", 61),
    ("avutil", 59),
    ("swresample", 5),
    ("swscale", 8),
];

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn get_configuration() -> Result<&'static str> {
    let configurations = [("standard", cfg!(feature = "standard"))];
    let mut enabled = configurations.iter().filter(|(_, enabled)| *enabled);
    let name = enabled.next().map(|(name, _)| *name).unwrap_or("standard");
    if enabled.next().is_some() {
        return Err("Select only one FFmpeg configuration".into());
    }
    Ok(name)
}

enum Source {
    Local(PathBuf),
    Release(reqwest::blocking::Client),
}

impl Source {
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        match self {
            Source::Local(dir) => {
                let path = dir.join(name);
                println!("cargo:rerun-if-changed={}", path.display());
                Ok(fs::read(&path).map_err(|e| format!("{}: {}", path.display(), e))?)
            }
            Source::Release(client) => {
                let url = format!(
                    "https://github.com/federico-terzi/effempeg/releases/download/{RELEASE}/{name}"
                );
                Ok(client
                    .get(url)
                    .send()?
                    .error_for_status()?
                    .bytes()?
                    .to_vec())
            }
        }
    }

    fn verified(&self, name: &str, checksums: &str) -> Result<Vec<u8>> {
        let mut matches = checksums.lines().filter_map(|line| {
            let (digest, file) = line.split_once("  ")?;
            (file == name).then_some(digest)
        });
        let digest = matches
            .next()
            .ok_or_else(|| format!("Missing checksum for {name}"))?;
        if matches.next().is_some() {
            return Err(format!("Duplicate checksum for {name}").into());
        }
        let bytes = self.read(name)?;
        if format!("{:x}", Sha256::digest(&bytes)) != digest {
            return Err(format!("SHA-256 mismatch for {name}").into());
        }
        Ok(bytes)
    }
}

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=EFFEMPEG_ASSET_DIR");
    let target = env::var("TARGET")?;
    let configuration = get_configuration()?;
    let macos = match target.as_str() {
        "aarch64-apple-darwin" | "x86_64-apple-darwin" => true,
        "x86_64-pc-windows-msvc" => false,
        _ => return Err(format!("Unsupported FFmpeg target {target}").into()),
    };
    let source = match env::var_os("EFFEMPEG_ASSET_DIR") {
        Some(dir) => Source::Local(PathBuf::from(dir).canonicalize()?),
        None => Source::Release(
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(180))
                .build()?,
        ),
    };
    let checksums = String::from_utf8(source.read("SHA256SUMS")?)?;
    let bindings = source.verified(&format!("{configuration}_bindings_{target}.rs"), &checksums)?;
    let archive = source.verified(
        &format!("{configuration}_sharedlibs_{target}.zip"),
        &checksums,
    )?;

    // Cargo preserves OUT_DIR. Only expose a complete, verified pair to the compiler.
    let out = PathBuf::from(env::var("OUT_DIR")?);
    let staging = tempfile::tempdir_in(&out)?;
    zip_extract::extract(Cursor::new(archive), staging.path(), true)?;
    fs::write(staging.path().join("bindings.rs"), bindings)?;
    // macOS archives have an extra FFmpeg/ directory above SHARED_LIBS/.
    let lib_dir = |root: PathBuf| {
        if macos {
            root.join("SHARED_LIBS")
        } else {
            root
        }
    };
    let libs = lib_dir(staging.path().to_owned());
    for (name, major) in LIBRARIES {
        let files = if macos {
            [
                format!("lib{name}.dylib"),
                format!("lib{name}.{major}.dylib"),
            ]
        } else {
            [format!("{name}.lib"), format!("{name}-{major}.dll")]
        };
        for file in &files {
            if !libs.join(file).is_file() {
                return Err(
                    format!("Missing {file} in {configuration} archive for {target}").into(),
                );
            }
        }
    }

    let dest = out.join("native");
    if dest.exists() {
        fs::remove_dir_all(&dest)?;
    }
    fs::rename(staging.path(), &dest)?;
    println!("cargo:rustc-link-search=native={}", lib_dir(dest).display());
    for (name, _) in LIBRARIES {
        println!("cargo:rustc-link-lib=dylib={name}");
    }
    Ok(())
}
