//! DPR2 のモデルから、鏡像の重複を省いた DPRM を作ります（Web 版で配るファイル）。
//!
//! ```sh
//! cargo run --release -p deft_reversi_web_engine --example compact-model -- deft-eval-v4.dpr2 deft-eval-v4.dprm
//! gzip -9 deft-eval-v4.dprm
//! ```
//!
//! 書き出したあと読み直し、元のモデルと同じ内容になることを確かめます。
use deft_reversi_web_engine::{Model, compact_mirrored};
use std::{error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: compact-model <input.dpr2> <output.dprm>".into());
    };
    let dpr2 = fs::read(input)?;
    let dprm = compact_mirrored(&dpr2)?;
    let written = |bytes: &[u8]| -> Result<Vec<u8>, Box<dyn Error>> {
        let mut out = Vec::new();
        Model::from_bytes(bytes)?.write_to(&mut out)?;
        Ok(out)
    };
    if written(&dprm)? != written(&dpr2)? {
        return Err("the compacted model does not read back the same".into());
    }
    fs::write(output, &dprm)?;
    println!("{} bytes -> {} bytes", dpr2.len(), dprm.len());
    Ok(())
}
