//! 評価モデルファイル（DPR2 v6 形式）の読み書きを行うモジュールです。
//!
//! DPR2（Deft Pattern Reversi v2）はこのエンジン専用のバイナリ形式で、
//! 純 NNUE 評価ネットワーク（`OPN4` + 任意の終盤軽量オーダリング `O16A`/`O16B`）、
//! および ProbCut（浅い探索の結果から深い探索での枝刈り可否を統計的に予測する手法）の較正データを格納します。
//!
//! バイナリレイアウト（リトルエンディアン）:
//! - 先頭にマジックナンバー `DPR2`、続いてバージョン番号 `u32`（現行は `6` のみ）
//! - 60 フェーズ（空きマス数ごとの段階）分の `i16` メタ情報（128 個の着手可能数重みとバイアス、計 15.5 KiB）
//! - ネットワーク部：`OPN4` タグ + 純 NNUE 本体（`evaluation/pure_nnue.rs`・`evaluation/ord16.rs` 参照）、
//!   またはテスト用ダミーモデルを示す `ZERO` タグ
//! - 任意：`MPC2` タグ、選択率ステージ数（`u8`）、各ステージのパーセント値（`u8`）と
//!   中盤用・終盤完全読み用の標準偏差倍率（`f64` × 2）、続いてルール数（`u32`）と各ルール
//!   （`exact: u8`, `depth: u8`, `empties: u8`, `shallow_depth: u8`, `slope/intercept/deviation: f64`）。
//!   ステージ列はエンジンの [`ProbCutSigmas::STAGES`] と一致していなければなりません。
//! - 任意：`MPC2` ブロックの直後に `SM1\0` ブロック（[`SigmaMultModel`] のバイナリ形式そのまま）を
//!   連結できます。評価関数・ProbCut 較正・局面依存 MPC 倍率モデルを 1 ファイルで配布・読み込みできます。
use crate::{
    SigmaMultModel,
    evaluation::PatternModel,
    search::{ProbCutRule, ProbCutSigmas, validate_calibration},
};
use std::{
    io::{self, Read, Write},
    path::Path,
    sync::Arc,
};

/// 現行エンジンがサポートする DPR2 フォーマットバージョンです。
pub(crate) const DPR2_VERSION: u32 = 6;

/// DPR2 v6 ファイル形式上の最大許容サイズ（最大 60 バケット OPN4 + 最大 16 バケット Ord16 + MPC2 + SM1 余裕込みで 2.5 GiB）です。
const MAX_DPR2_FILE_BYTES: u64 = 2_560 * 1024 * 1024;

fn read_bounded_file(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let path = path.as_ref();
    let len = std::fs::metadata(path)?.len();
    if len > MAX_DPR2_FILE_BYTES {
        return Err(invalid_data(format!(
            "DPR2 model file too large ({len} bytes, max {MAX_DPR2_FILE_BYTES})"
        )));
    }
    std::fs::read(path)
}

/// `InvalidData` 種別の `io::Error` を生成するヘルパー関数です。
pub(crate) fn invalid_data(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

/// モデルに付随する ProbCut ルール群と各選択率ステージの偏差倍率です。
#[derive(Clone, Debug)]
pub(crate) struct Calibration {
    /// 適用条件（探索深さ・空きマス数・完全読みフラグ）ごとの線形回帰パラメータです。
    pub rules: Vec<ProbCutRule>,
    /// 各選択率ステージにおける中盤・終盤用の偏差倍率（標準偏差 σ の倍率）です。
    pub sigmas: ProbCutSigmas,
}

/// 評価関数の重みと、含まれる場合は ProbCut 較正データ・局面依存 MPC 倍率モデルを保持するモデルです。
///
/// 較正データを持たないモデルでは、そのままでは枝刈りなしの全幅探索のみが動作します。
/// 選択探索（ProbCut による枝刈り）を有効にするには、較正済みモデルを使うか、
/// `tuning` 機能を有効にしてルールを組み込む必要があります。
#[derive(Clone)]
pub struct Model {
    pub(crate) pattern: PatternModel,
    pub(crate) calibration: Option<Calibration>,
    pub(crate) sigma_mult: Option<Arc<SigmaMultModel>>,
}
impl Model {
    /// 指定パスの DPR2 モデルファイルを読み込みます。
    pub fn from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&read_bounded_file(path)?)
    }
    /// メモリ上のバイト列から DPR2 v6 モデルをデコードします。
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let (pattern, mut rest, calibrated) = read_weights(bytes)?;
        let calibration = if calibrated {
            Some(read_calibration(&mut rest)?)
        } else {
            None
        };
        let sigma_mult = if calibration.is_some()
            && (rest.starts_with(b"SM1\0") || rest.starts_with(b"SM2\0"))
        {
            let sm = SigmaMultModel::from_bytes(rest)?;
            if !sm.is_compatible_with(&pattern) {
                return Err(invalid_data(
                    "embedded sigma_mult is incompatible with OPN4 model",
                ));
            }
            rest = &[];
            Some(Arc::new(sm))
        } else {
            None
        };
        if !rest.is_empty() {
            return Err(invalid_data("trailing model data"));
        }
        Ok(Self {
            pattern,
            calibration,
            sigma_mult,
        })
    }
    /// モデルファイルから ProbCut 較正部分（および同梱 `sigma_mult`）を無視して評価重みだけを読み込みます。
    /// 旧較正を含むモデルに対して、新しいルールで較正をやり直す用途で使います。
    #[cfg(feature = "tuning")]
    pub fn weights_from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let bytes = read_bounded_file(path)?;
        let (pattern, _, _) = read_weights(&bytes)?;
        Ok(Self::from_pattern(pattern))
    }
    /// 既存の較正データ・`sigma_mult` を保持したまま、OPN4 の終盤軽量オーダリング専用 16ch ネットを差し替えます。
    #[cfg(feature = "tuning")]
    pub fn with_ord16(mut self, ord16: Option<crate::evaluation::pure_nnue::EndgameOrd16>) -> Self {
        self.pattern = self.pattern.with_ord16(ord16);
        self
    }
    /// モデルが ProbCut 較正データを保持しているかを返します。
    pub fn has_calibration(&self) -> bool {
        self.calibration.is_some()
    }
    /// モデルが局面依存 MPC 倍率モデル（`sigma_mult`）を同梱しているかを返します。
    pub fn has_sigma_mult(&self) -> bool {
        self.sigma_mult.is_some()
    }
    /// 同梱されている局面依存 MPC 倍率モデルへの参照を返します。
    pub fn sigma_mult(&self) -> Option<&Arc<SigmaMultModel>> {
        self.sigma_mult.as_ref()
    }
    /// モデルを DPR2 v6 形式で書き出します。
    pub fn write_to(&self, mut out: impl Write) -> io::Result<()> {
        if self.sigma_mult.is_some() && self.calibration.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sigma_mult requires ProbCut calibration",
            ));
        }
        out.write_all(b"DPR2")?;
        out.write_all(&DPR2_VERSION.to_le_bytes())?;
        self.pattern.write_phase_meta(&mut out)?;
        self.pattern.write_network(&mut out)?;
        if let Some(c) = &self.calibration {
            out.write_all(b"MPC2")?;
            out.write_all(&[ProbCutSigmas::STAGES.len() as u8])?;
            for (i, stage) in ProbCutSigmas::STAGES.iter().enumerate() {
                out.write_all(&[stage.percent()])?;
                out.write_all(&c.sigmas.midgame[i].to_le_bytes())?;
                out.write_all(&c.sigmas.exact[i].to_le_bytes())?;
            }
            out.write_all(&(c.rules.len() as u32).to_le_bytes())?;
            for r in &c.rules {
                out.write_all(&[u8::from(r.exact), r.depth, r.empties, r.shallow_depth])?;
                for v in [r.slope, r.intercept, r.deviation] {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
        }
        if let Some(sm) = &self.sigma_mult {
            sm.write_to(&mut out)?;
        }
        Ok(())
    }
    /// 較正データを持たない評価モデルだけから [`Model`] を構築します。
    #[cfg(feature = "tuning")]
    pub fn from_pattern(pattern: PatternModel) -> Self {
        Self {
            pattern,
            calibration: None,
            sigma_mult: None,
        }
    }
    /// 内部の [`PatternModel`] への参照を返します。
    #[cfg(feature = "tuning")]
    pub fn pattern(&self) -> &PatternModel {
        &self.pattern
    }
    /// 指定した ProbCut 較正データを検証のうえモデルへ組み込みます（[`Engine`](crate::Engine) と同じ検証を行います）。
    /// 較正を差し替えると既存の `sigma_mult` との対応が崩れるため、既存の同梱 `sigma_mult` はリセットします。
    #[cfg(feature = "tuning")]
    pub fn with_calibration(
        mut self,
        rules: Vec<ProbCutRule>,
        sigmas: ProbCutSigmas,
    ) -> Result<Self, crate::EngineError> {
        validate_calibration(&rules, &sigmas)?;
        self.calibration = Some(Calibration { rules, sigmas });
        self.sigma_mult = None;
        Ok(self)
    }
    /// 較正済みモデルへ局面依存 MPC 倍率モデル（`sigma_mult`）を検証のうえ同梱します。
    #[cfg(feature = "tuning")]
    pub fn with_sigma_mult(
        mut self,
        sigma_mult: SigmaMultModel,
    ) -> Result<Self, crate::EngineError> {
        if self.calibration.is_none() {
            return Err(crate::EngineError::InvalidCalibration(
                "sigma_mult requires ProbCut calibration",
            ));
        }
        if !sigma_mult.is_valid() {
            return Err(crate::EngineError::InvalidCalibration(
                "sigma_mult scale or sigmas are invalid",
            ));
        }
        if !sigma_mult.has_default_runtime_config() {
            return Err(crate::EngineError::InvalidCalibration(
                "embedded sigma_mult requires default runtime config",
            ));
        }
        if !sigma_mult.is_compatible_with(&self.pattern) {
            return Err(crate::EngineError::InvalidCalibration(
                "sigma_mult is incompatible with OPN4 model",
            ));
        }
        self.sigma_mult = Some(Arc::new(sigma_mult));
        Ok(self)
    }
    /// 同梱されている `sigma_mult` を取り除いたモデルを返します。
    #[cfg(feature = "tuning")]
    pub fn without_sigma_mult(mut self) -> Self {
        self.sigma_mult = None;
        self
    }
    /// モデルが持つ ProbCut ルールと偏差倍率を返します（未較正なら `None`）。
    #[cfg(feature = "tuning")]
    pub fn calibration(&self) -> Option<(&[ProbCutRule], ProbCutSigmas)> {
        self.calibration.as_ref().map(|c| (&c.rules[..], c.sigmas))
    }
    /// 内蔵 `OPN4` ネットワークの進行度バケット数を返します（未搭載なら `None`）。
    #[cfg(feature = "tuning")]
    pub fn opn4_buckets(&self) -> Option<usize> {
        self.pattern.pure_nnue().map(|n| n.config().n_buckets)
    }
    /// 指定局面に対する `OPN4` 1 層目中間特徴量 `(bucket, x[128])` を返します（`SM2` 学習用）。
    #[cfg(feature = "tuning")]
    pub fn extract_opn4_l1(&self, board: &crate::Board) -> Option<(u8, [i16; 128])> {
        let state = crate::evaluation::EvalState::from_board(*board);
        let l1 = self.pattern.extract_l1_with_moves(
            board,
            state.current_indices(),
            board.get_moves(),
        )?;
        Some((l1.bucket, l1.x))
    }
}

/// DPR2 v6 の評価重みとネットワーク部を読み込み、残りのバイト列と較正データの有無フラグを返します。
fn read_weights(mut bytes: &[u8]) -> io::Result<(PatternModel, &[u8], bool)> {
    let mut header = [0; 8];
    bytes.read_exact(&mut header)?;
    if &header[..4] != b"DPR2" {
        return Err(invalid_data("not a DPR2 model"));
    }
    let version = u32::from_le_bytes(header[4..].try_into().unwrap());
    if version != DPR2_VERSION {
        return Err(invalid_data(format!(
            "unsupported DPR2 version {version} (expected {DPR2_VERSION})"
        )));
    }
    let pattern = PatternModel::read_phase_meta(&mut bytes)?.read_network_slice(&mut bytes)?;
    let calibrated = !bytes.is_empty();
    Ok((pattern, bytes, calibrated))
}

/// `MPC2` ブロックから ProbCut ステージ倍率とルール群を読み込んで検証します。
fn read_calibration(input: &mut &[u8]) -> io::Result<Calibration> {
    const REFIT: &str = "fit the calibration again (`train mpc --fit-only`)";
    let mut tag = [0; 4];
    input.read_exact(&mut tag)?;
    if &tag == b"MPC1" {
        return Err(invalid_data(format!(
            "the ProbCut calibration is for the stages of an earlier engine; {REFIT}"
        )));
    }
    if &tag != b"MPC2" {
        return Err(invalid_data("missing ProbCut calibration"));
    }
    let mut count = [0; 1];
    input.read_exact(&mut count)?;
    let mut percents = Vec::new();
    let mut multiples = Vec::new();
    for _ in 0..count[0] {
        let mut stage = [0; 17];
        input.read_exact(&mut stage)?;
        percents.push(stage[0]);
        multiples
            .push([&stage[1..9], &stage[9..]].map(|b| f64::from_le_bytes(b.try_into().unwrap())));
    }
    let stages = ProbCutSigmas::STAGES.map(|stage| stage.percent());
    if percents != stages {
        return Err(invalid_data(format!(
            "the ProbCut calibration is for the stages {percents:?}%, the engine's are \
             {stages:?}%; {REFIT}"
        )));
    }
    let sigmas = ProbCutSigmas {
        midgame: std::array::from_fn(|i| multiples[i][0]),
        exact: std::array::from_fn(|i| multiples[i][1]),
    };
    let mut count = [0; 4];
    input.read_exact(&mut count)?;
    let count = u32::from_le_bytes(count) as usize;
    // 各 (exact, depth, empties) の組み合わせは最大 1 回だけ現れます。
    if count > 2 * 61 * 61 {
        return Err(invalid_data("too many ProbCut rules"));
    }
    let mut rules = Vec::with_capacity(count);
    for _ in 0..count {
        let mut head = [0; 4];
        input.read_exact(&mut head)?;
        if head[0] > 1 {
            return Err(invalid_data("invalid ProbCut rule"));
        }
        let mut v = [0.0; 3];
        for x in &mut v {
            let mut b = [0; 8];
            input.read_exact(&mut b)?;
            *x = f64::from_le_bytes(b);
        }
        rules.push(ProbCutRule {
            exact: head[0] == 1,
            depth: head[1],
            empties: head[2],
            shallow_depth: head[3],
            slope: v[0],
            intercept: v[1],
            deviation: v[2],
        });
    }
    validate_calibration(&rules, &sigmas).map_err(invalid_data)?;
    Ok(Calibration { rules, sigmas })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Board, evaluation::PHASE_COUNT};

    fn model_with_bias() -> PatternModel {
        let mobility = [[0i16; 128]; PHASE_COUNT];
        let bias: [i16; PHASE_COUNT] = std::array::from_fn(|p| (p as i16 + 1) * 128);
        PatternModel::from_phase_meta(&mobility, &bias).unwrap()
    }

    #[test]
    fn v6_round_trip_with_and_without_calibration() {
        let pattern = model_with_bias();
        let plain = Model {
            pattern: pattern.clone(),
            calibration: None,
            sigma_mult: None,
        };
        let mut bare = Vec::new();
        plain.write_to(&mut bare).unwrap();
        assert_eq!(&bare[..8], b"DPR2\x06\x00\x00\x00");
        let read = Model::from_bytes(&bare).unwrap();
        assert!(!read.has_calibration());
        let board = Board::new();
        assert_eq!(read.pattern.evaluate(&board), 1);
        assert_eq!(read.pattern.evaluate(&board.board_after_move(1 << 19)), 2);

        let mut sigmas = ProbCutSigmas::NORMAL;
        sigmas.exact[4] = 3.0;
        let rules = crate::mpc::legacy_main_rules();
        let calibrated = Model {
            pattern,
            calibration: Some(Calibration {
                rules: rules.clone(),
                sigmas,
            }),
            sigma_mult: None,
        };
        let mut with_mpc = Vec::new();
        calibrated.write_to(&mut with_mpc).unwrap();
        assert_eq!(&with_mpc[..8], b"DPR2\x06\x00\x00\x00");
        assert_eq!(&with_mpc[..bare.len()], &bare[..]);
        let read = Model::from_bytes(&with_mpc).unwrap();
        let c = read.calibration.unwrap();
        assert_eq!(c.sigmas, sigmas);
        assert_eq!(c.rules.len(), rules.len());
        assert!(c.rules.iter().zip(&rules).all(|(a, b)| a.exact == b.exact
            && (a.depth, a.empties, a.shallow_depth) == (b.depth, b.empties, b.shallow_depth)
            && a.slope.to_bits() == b.slope.to_bits()
            && a.intercept.to_bits() == b.intercept.to_bits()
            && a.deviation.to_bits() == b.deviation.to_bits()));

        // 途中で切れたデータ、末尾に余分なバイトがあるデータ、旧バージョン (1..=5) / 未知バージョン、不整合なデータは拒否します。
        assert!(Model::from_bytes(&with_mpc[..with_mpc.len() - 1]).is_err());
        let mut longer = with_mpc.clone();
        longer.push(0);
        assert!(Model::from_bytes(&longer).is_err());
        for bad_ver in [1u8, 2, 3, 4, 5, 9] {
            let mut wrong = with_mpc.clone();
            wrong[4] = bad_ver;
            assert!(Model::from_bytes(&wrong).is_err());
        }
        assert!(Model::from_bytes(b"{\"format_version\":4}").is_err());
        // 重みデータの後ろには、タグ、ステージ数、そして各ステージのパーセント値と 2 つの倍率が並びます。
        let stages = bare.len() + 5;
        let mut bad_sigma = with_mpc.clone();
        bad_sigma[stages + 1..stages + 9].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(Model::from_bytes(&bad_sigma).is_err());
        // 較正データには対象ステージ列が記録されており、現在のエンジンのステージと一致するものだけを読み込みます。
        assert_eq!(with_mpc[stages], 83);
        let mut other_stage = with_mpc.clone();
        other_stage[stages] = 77;
        let error = Model::from_bytes(&other_stage).err().unwrap().to_string();
        assert!(error.contains("[77, 85, 95, 98, 99]"), "{error}");
        let mut earlier = with_mpc.clone();
        earlier[bare.len()..bare.len() + 4].copy_from_slice(b"MPC1");
        let error = Model::from_bytes(&earlier).err().unwrap().to_string();
        assert!(error.contains("earlier engine"), "{error}");
        // 旧形式の較正が含まれていても、評価重みだけは読み込んで較正をやり直せます。
        #[cfg(feature = "tuning")]
        {
            let path = std::env::temp_dir().join(format!("deft-mpc1-{}.dpr2", std::process::id()));
            std::fs::write(&path, &earlier).unwrap();
            let weights = Model::weights_from_file(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert!(!weights.has_calibration());
            assert_eq!(weights.pattern.evaluate(&board), 1);
        }
    }
}
