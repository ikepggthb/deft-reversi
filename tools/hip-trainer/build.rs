use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_hip(hipcc: &str, hip_arch: &str, src: &PathBuf, lib: &PathBuf) {
    let status = Command::new(hipcc)
        .args(["-O3", "-shared", "-fPIC"])
        .arg(format!("--offload-arch={hip_arch}"))
        .arg(src)
        .arg("-o")
        .arg(lib)
        .status()
        .unwrap_or_else(|e| {
            panic!("failed to invoke `{hipcc}` (set HIPCC/ROCM_PATH if ROCm is elsewhere): {e}")
        });
    assert!(
        status.success(),
        "`{hipcc}` failed with status {status} while compiling {}",
        src.display()
    );
}

fn main() {
    println!("cargo:rerun-if-changed=m3_hip.hip");
    println!("cargo:rerun-if-changed=plan_ab.hip");
    println!("cargo:rerun-if-changed=plan_ab2.hip");
    println!("cargo:rerun-if-changed=pure_nnue.hip");
    println!("cargo:rerun-if-env-changed=HIP_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIPCC");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rocm_path = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
    let hip_arch = env::var("HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let hipcc = env::var("HIPCC").unwrap_or_else(|_| {
        let candidate = PathBuf::from(&rocm_path).join("bin").join("hipcc");
        if candidate.exists() {
            candidate.to_string_lossy().into_owned()
        } else {
            "hipcc".to_string()
        }
    });

    compile_hip(
        &hipcc,
        &hip_arch,
        &manifest_dir.join("m3_hip.hip"),
        &out_dir.join("libm3_hip.so"),
    );
    compile_hip(
        &hipcc,
        &hip_arch,
        &manifest_dir.join("plan_ab.hip"),
        &out_dir.join("libplan_ab.so"),
    );
    compile_hip(
        &hipcc,
        &hip_arch,
        &manifest_dir.join("plan_ab2.hip"),
        &out_dir.join("libplan_ab2.so"),
    );
    compile_hip(
        &hipcc,
        &hip_arch,
        &manifest_dir.join("pure_nnue.hip"),
        &out_dir.join("libpure_nnue.so"),
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={rocm_path}/lib");
    println!("cargo:rustc-link-lib=dylib=m3_hip");
    println!("cargo:rustc-link-lib=dylib=plan_ab");
    println!("cargo:rustc-link-lib=dylib=plan_ab2");
    println!("cargo:rustc-link-lib=dylib=pure_nnue");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_path}/lib");
}
