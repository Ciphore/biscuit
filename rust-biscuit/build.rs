use std::env;
use std::fs;
use std::path::PathBuf;

const SEO_ASSETS: [&str; 4] = ["robots.txt", "sitemap.xml", "favicon.svg", "og.png"];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let static_dir = manifest_dir.join("../server/static");

    println!("cargo:rerun-if-changed={}", static_dir.display());

    for name in SEO_ASSETS {
        let src = static_dir.join(name);
        let dst = out_dir.join(name);
        println!("cargo:rerun-if-changed={}", src.display());
        if src.is_file() {
            let bytes = fs::read(&src).unwrap_or_else(|e| {
                panic!("failed reading optional SEO asset {}: {e}", src.display())
            });
            fs::write(&dst, bytes).unwrap_or_else(|e| {
                panic!("failed writing staged SEO asset {}: {e}", dst.display())
            });
        } else {
            fs::write(&dst, []).unwrap_or_else(|e| {
                panic!("failed writing empty placeholder {}: {e}", dst.display())
            });
        }
    }
}
