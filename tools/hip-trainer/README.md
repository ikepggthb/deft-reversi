# M3 HIP Trainer (`tools/hip-trainer`)

AMD ROCm / HIP native trainer for the M3 (`Direct128PwB6W2_16` / `OPN3`) evaluation model.

Kept outside the root Cargo workspace so standard CPU / Windows builds do not require ROCm.

## Requirements

- Linux with AMD ROCm (`hipcc` and `libamdhip64.so`, default `/opt/rocm`)
- RDNA 3 / RDNA 4 GPU (default target `gfx1201`, RX 9070 XT)

## Build

`build.rs` compiles `m3_hip.hip` into `$OUT_DIR/libm3_hip.so` automatically:

```bash
cd tools/hip-trainer
cargo build --release
```

Override ROCm path or GPU architecture with environment variables if needed:

```bash
HIP_ARCH=gfx1100 ROCM_PATH=/opt/rocm cargo build --release
```

## Usage

Verify bit-exact GPU feature extraction against `deft_reversi_engine`:

```bash
./target/release/m3-hip-trainer --data ../../local/data/train-v4-all --out-dir /tmp/verify --verify-only
```

Train 8 epochs (production M3 recipe):

```bash
./target/release/m3-hip-trainer \
  --data ../../local/data/train-v4-all \
  --out-dir ../../local/research/run-m3 \
  --epochs 8 --groups 6 --batch 256 \
  --embedding-lr 0.0015 --emb-decay 0.08 \
  --dense-lr 0.005 --decay 0.002 \
  --linear-lr 0.3 --l2 0.0001 \
  --huber-delta 8.0 --min-lr-ratio 0.01 \
  --mirror-mode alternate --seed 1
```
