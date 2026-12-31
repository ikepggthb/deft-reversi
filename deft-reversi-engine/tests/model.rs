use deft_reversi_engine::*;
use std::io::Cursor;
#[test]
fn model_roundtrip_and_input_validation() {
    let original = PatternModel::zero();
    let mut bytes = Vec::new();
    original.write_to(&mut bytes).unwrap();
    let decoded = PatternModel::read_from(Cursor::new(&bytes)).unwrap();
    assert_eq!(
        decoded.evaluate(&Board::new()),
        original.evaluate(&Board::new())
    );
    assert!(PatternModel::read_from(Cursor::new(&bytes[..bytes.len() - 1])).is_err());
    bytes.push(0);
    assert!(PatternModel::read_from(Cursor::new(&bytes)).is_err());
    assert!(PatternModel::read_from(Cursor::new(b"unknown")).is_err());
    assert!(PatternModel::from_phase_meta(&[], &[]).is_err());
}

#[test]
fn calibration_travels_with_the_model_and_bad_calibrations_are_rejected() {
    let plain = Model::from_pattern(PatternModel::zero());
    assert!(!plain.has_calibration());
    let mut sigmas = ProbCutSigmas::NORMAL;
    sigmas.midgame[0] = 1.3;
    let model = plain
        .clone()
        .with_calibration(legacy_main_rules(), sigmas)
        .unwrap();
    let mut bytes = Vec::new();
    model.write_to(&mut bytes).unwrap();
    let read = Model::from_bytes(&bytes).unwrap();
    assert!(read.has_calibration());

    // The engine takes the calibration from the model: the same settings as
    // installing the rules by hand.
    let options = EngineOptions::default().tt_mib(1);
    let from_file = Engine::new(read.clone(), options).unwrap();
    let mut by_hand = Engine::new(plain.clone(), options).unwrap();
    by_hand
        .set_probcut_calibration(legacy_main_rules(), sigmas)
        .unwrap();
    let settings = |e: &Engine| {
        let mut out = Vec::new();
        e.write_analysis_settings(&mut out).unwrap();
        out
    };
    assert_eq!(settings(&from_file), settings(&by_hand));

    // Without a calibration, selective searches are refused, full ones run.
    let mut bare = Engine::new(plain.clone(), options).unwrap();
    let selective = SearchRequest::new(Goal::Depth(4)).selectivity(Selectivity::Percent83);
    assert!(matches!(
        bare.search(Board::new(), &selective),
        Err(EngineError::InvalidCalibration(_))
    ));
    assert!(
        bare.search(Board::new(), &SearchRequest::new(Goal::Depth(4)))
            .is_ok()
    );
    bare.set_model(read).unwrap();
    assert!(bare.search(Board::new(), &selective).is_ok());

    // Invalid rules or multiples never make a model.
    let mut rules = legacy_main_rules();
    rules[0].shallow_depth = rules[0].depth;
    assert!(plain.clone().with_calibration(rules, sigmas).is_err());
    let mut rules = legacy_main_rules();
    rules.push(rules[0]);
    assert!(plain.clone().with_calibration(rules, sigmas).is_err());
    let mut bad = sigmas;
    bad.exact[0] = 3.0;
    assert!(plain.with_calibration(legacy_main_rules(), bad).is_err());
}

fn sample_opn4(head_bias: f32) -> PatternModel {
    let cfg = PureNnueConfig::new(1);
    let emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM];
    let hlen = cfg.head_len();
    let mut head = vec![0.0f32; hlen];
    head[cfg.off_bias()] = head_bias;
    let heads = vec![head; PHASE_COUNT];
    let net = PureNnueNetwork::from_f32(cfg, &emb, &heads).unwrap();
    PatternModel::from_pure_nnue(&[[0; 128]; PHASE_COUNT], &[0; PHASE_COUNT], net).unwrap()
}

#[test]
fn evaluation_model_output_includes_the_networks() {
    let zero = PatternModel::zero();
    let opn4_a = sample_opn4(0.0);
    let opn4_b = sample_opn4(3.0);
    let identity = |pattern: PatternModel| {
        let model = Model::from_pattern(pattern)
            .with_calibration(legacy_main_rules(), ProbCutSigmas::NORMAL)
            .unwrap();
        let engine = Engine::new(model, EngineOptions::default().tt_mib(1)).unwrap();
        let mut out = Vec::new();
        engine.write_evaluation_model(&mut out).unwrap();
        out
    };
    let (plain, with_net_a, with_net_b) = (
        identity(zero.clone()),
        identity(opn4_a.clone()),
        identity(opn4_b),
    );
    let mut expected_zero = Vec::new();
    zero.write_to(&mut expected_zero).unwrap();
    assert_eq!(plain, expected_zero);
    assert_ne!(plain, with_net_a);
    assert_ne!(with_net_a, with_net_b);
    // The output is a model file without a calibration.
    let read = Model::from_bytes(&with_net_a).unwrap();
    assert!(!read.has_calibration());
    let board = Board::new();
    assert_eq!(read.pattern().evaluate(&board), opn4_a.evaluate(&board));
}

#[test]
fn opn4_model_round_trips_and_rejects_legacy_ord_head() {
    let pattern = sample_opn4(2.5);
    let mut bytes = Vec::new();
    Model::from_pattern(pattern.clone())
        .write_to(&mut bytes)
        .unwrap();
    assert_eq!(&bytes[..8], b"DPR2\x06\x00\x00\x00");
    assert!(bytes.windows(4).any(|w| w == b"OPN4"));
    let read = Model::from_bytes(&bytes).unwrap();
    let mut again = Vec::new();
    read.write_to(&mut again).unwrap();
    assert_eq!(again, bytes);
    assert_eq!(
        read.pattern().evaluate(&Board::new()),
        pattern.evaluate(&Board::new())
    );
    // Legacy Ord-1/2/3 header (non-zero mode in the final 7 bytes) is rejected.
    let mut legacy_ord = bytes.clone();
    let n = legacy_ord.len();
    legacy_ord[n - 7] = 1;
    assert!(Model::from_bytes(&legacy_ord).is_err());
}

#[test]
fn global_inputs_count_moves_and_discs() {
    let board = Board::new();
    // Four moves each, two discs.
    assert_eq!(global_inputs(&board), [16, 16, 4]);
    // A full board: nobody can move.
    let full = Board::from_bits(u64::MAX >> 24, !(u64::MAX >> 24)).unwrap();
    assert_eq!(global_inputs(&full), [0, 0, 80]);
}

#[test]
fn sigma_mult_travels_with_the_model_and_matches_manual_installation() {
    let sm_bytes = {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"SM1\0");
        raw.push(0); // feature_set = Globals only (137 rows)
        raw.push(3); // head_mode = Single (1 head)
        raw.push(1); // use_eval = 1
        raw.push(16); // HIDDEN
        raw.extend_from_slice(&1u32.to_le_bytes()); // n_heads
        raw.extend_from_slice(&137u32.to_le_bytes()); // total_rows
        let mut recal = ProbCutSigmas::NORMAL;
        recal.midgame[0] = 1.25;
        recal.exact[4] = 2.85;
        for s in recal.midgame.iter().chain(recal.exact.iter()) {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for i in 0..(137 * 16) {
            raw.extend_from_slice(&(((i % 19) as i16) - 9).to_le_bytes());
        }
        for k in 0..16 {
            let w = if k % 2 == 0 { 0.001f32 } else { -0.0005f32 };
            raw.extend_from_slice(&w.to_le_bytes());
        }
        raw
    };
    let sm = SigmaMultModel::from_bytes(&sm_bytes).unwrap();
    let plain = Model::from_pattern(PatternModel::zero());
    // Uncalibrated model rejects embedding sigma_mult.
    assert!(plain.clone().with_sigma_mult(sm.clone()).is_err());

    let calibrated = plain
        .clone()
        .with_calibration(legacy_main_rules(), ProbCutSigmas::NORMAL)
        .unwrap();
    assert!(!calibrated.has_sigma_mult());

    // Non-default runtime config is rejected for embedding.
    let mut non_default = sm.clone();
    non_default.scale = 1.05;
    assert!(calibrated.clone().with_sigma_mult(non_default).is_err());

    let packed = calibrated.clone().with_sigma_mult(sm.clone()).unwrap();
    assert!(packed.has_sigma_mult());
    let mut bytes = Vec::new();
    packed.write_to(&mut bytes).unwrap();
    let read = Model::from_bytes(&bytes).unwrap();
    assert!(read.has_calibration());
    assert!(read.has_sigma_mult());
    let mut again = Vec::new();
    read.write_to(&mut again).unwrap();
    assert_eq!(again, bytes);

    // Trailing bytes after SM1 are rejected.
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(Model::from_bytes(&trailing).is_err());

    // Engine::new(read) matches Engine::new(calibrated) + set_sigma_mult(sm) identically.
    let options = EngineOptions::default().tt_mib(1);
    let from_file = Engine::new(read.clone(), options).unwrap();
    assert!(from_file.has_sigma_mult());
    let mut by_hand = Engine::new(calibrated.clone(), options).unwrap();
    assert!(!by_hand.has_sigma_mult());
    by_hand
        .set_sigma_mult(Some(std::sync::Arc::new(sm)))
        .unwrap();
    let settings = |e: &Engine| {
        let mut out = Vec::new();
        e.write_analysis_settings(&mut out).unwrap();
        out
    };
    assert_eq!(settings(&from_file), settings(&by_hand));

    // Mutating public `sigmas` before embedding preserves the exact analysis fingerprint across round trips.
    let mut updated_sm = SigmaMultModel::from_bytes(&sm_bytes).unwrap();
    updated_sm.sigmas.midgame[0] = 1.4;
    let updated_packed = calibrated
        .clone()
        .with_sigma_mult(updated_sm.clone())
        .unwrap();
    let mut updated_bytes = Vec::new();
    updated_packed.write_to(&mut updated_bytes).unwrap();
    let updated_read = Model::from_bytes(&updated_bytes).unwrap();
    let in_memory = Engine::new(updated_packed, options).unwrap();
    let from_reloaded = Engine::new(updated_read, options).unwrap();
    assert_eq!(settings(&in_memory), settings(&from_reloaded));

    // Replacing ProbCut rules clears a model-inherited sigma_mult, but preserves an explicit override.
    let mut from_model_rules = Engine::new(read.clone(), options).unwrap();
    from_model_rules
        .set_probcut_calibration(legacy_main_rules(), ProbCutSigmas::NORMAL)
        .unwrap();
    assert!(!from_model_rules.has_sigma_mult());
    by_hand
        .set_probcut_calibration(legacy_main_rules(), ProbCutSigmas::NORMAL)
        .unwrap();
    assert!(by_hand.has_sigma_mult());

    // set_model installs and clears embedded sigma_mult cleanly.
    let mut switched = Engine::new(plain, options).unwrap();
    assert!(!switched.has_sigma_mult());
    switched.set_model(read).unwrap();
    assert!(switched.has_sigma_mult());
    assert_eq!(settings(&switched), settings(&from_file));
    switched.set_model(calibrated).unwrap();
    assert!(!switched.has_sigma_mult());

    // weights_from_file strips both MPC2 and SM1.
    let path = std::env::temp_dir().join(format!("deft-sm1-{}.dpr2", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let weights = Model::weights_from_file(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(!weights.has_calibration());
    assert!(!weights.has_sigma_mult());
}

#[test]
fn truncated_huge_bucket_header_fails_without_huge_allocation() {
    // DPR2 v6 + 60 フェーズメタ + OPN4 タグ + n_buckets=60 のヘッダだけ（約 15.5 KiB）で即失敗すること。
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"DPR2\x06\x00\x00\x00");
    bytes.resize(8 + PHASE_COUNT * 129 * 2, 0);
    bytes.extend_from_slice(b"OPN4");
    bytes.extend_from_slice(&[OPN4_MAIN_DIM as u8, 0, 60, 2, OPN4_SECOND as u8, 1, 0, 0]);
    assert!(Model::from_bytes(&bytes).is_err());
    assert!(PatternModel::read_from(Cursor::new(&bytes)).is_err());
    assert!(PureNnueNetwork::read(Cursor::new(&bytes[8 + PHASE_COUNT * 129 * 2 + 4..])).is_err());

    // O16B 16-bucket 切り詰めも即失敗すること。
    let o16_short = [
        b'O',
        b'1',
        b'6',
        b'B',
        OPN4_ORD16_W2_DIM as u8,
        16 | 0x80,
        30,
        24,
    ];
    assert!(EndgameOrd16::read(Cursor::new(&o16_short)).is_err());
}

#[test]
fn opn4_and_ord16_validate_weights_ranges_and_indices() {
    // 1. Ord16 phase_start オーバーフローをパニックせず Err で拒否すること。
    assert!(EndgameOrd16::from_f32(1, usize::MAX, &[], &[vec![]]).is_err());

    // 2. from_f32 が NaN / Inf を拒否すること。
    let cfg = PureNnueConfig::new(1);
    let emb_len = OPN4_STATES * OPN4_MAIN_DIM;
    let hlen = cfg.head_len();
    let mut bad_emb = vec![0.0f32; emb_len];
    bad_emb[0] = f32::NAN;
    let zero_heads = vec![vec![0.0f32; hlen]; PHASE_COUNT];
    assert!(PureNnueNetwork::from_f32(cfg, &bad_emb, &zero_heads).is_err());

    let mut nan_heads = zero_heads.clone();
    nan_heads[0][0] = f32::INFINITY;
    let zero_emb = vec![0.0f32; emb_len];
    assert!(PureNnueNetwork::from_f32(cfg, &zero_emb, &nan_heads).is_err());

    let ord_emb = vec![0.0f32; OPN4_STATES * OPN4_ORD16_DIM];
    let mut ord_nan_heads = vec![vec![0.0f32; OPN4_ORD16_HEAD_LEN]; 1];
    ord_nan_heads[0][0] = f32::NAN;
    assert!(EndgameOrd16::from_f32(1, 36, &ord_emb, &ord_nan_heads).is_err());

    // 3. 推論時 i32 オーバーフローを起こす極端な有限重みを拒否すること。
    let mut ovf_skip_heads = zero_heads.clone();
    for ch in 0..OPN4_MAIN_DIM {
        ovf_skip_heads[0][cfg.off_skip_w() + ch] = 32.0;
    }
    assert!(PureNnueNetwork::from_f32(cfg, &zero_emb, &ovf_skip_heads).is_err());

    let mut ovf_w2_heads = zero_heads.clone();
    ovf_w2_heads[0][cfg.off_w2()..cfg.off_b2()].fill(1000.0);
    assert!(PureNnueNetwork::from_f32(cfg, &zero_emb, &ovf_w2_heads).is_err());

    let mut ord_ovf_heads = vec![vec![0.0f32; OPN4_ORD16_HEAD_LEN]; 1];
    let ord_off_skip = 3 * OPN4_ORD16_DIM
        + OPN4_ORD16_DIM
        + 32 * OPN4_ORD16_W2_DIM
        + OPN4_ORD16_W2_DIM
        + OPN4_ORD16_W2_DIM;
    for ch in 0..OPN4_ORD16_DIM {
        ord_ovf_heads[0][ord_off_skip + ch] = 32.0;
    }
    assert!(EndgameOrd16::from_f32(1, 36, &ord_emb, &ord_ovf_heads).is_err());

    // 4. 公開評価 API へ範囲外インデックスを渡すと UB ではなく境界チェックでパニックすること。
    let mut net = PureNnueNetwork::from_f32(cfg, &zero_emb, &zero_heads).unwrap();
    let ord_ok_heads = vec![vec![0.0f32; OPN4_ORD16_HEAD_LEN]; 1];
    let ord16 = EndgameOrd16::from_f32(1, 36, &ord_emb, &ord_ok_heads).unwrap();
    net.set_ord16(Some(ord16.clone()));

    let mut bad_idx = [0u16; FEATURE_COUNT];
    bad_idx[FEATURE_COUNT - 1] = u16::MAX;
    let board = Board::new();
    assert!(std::panic::catch_unwind(|| net.evaluate(0, &board, &bad_idx, 4, 4)).is_err());
    assert!(
        std::panic::catch_unwind(|| net.evaluate_ordering(36, &board, &bad_idx, 4, 4)).is_err()
    );
    assert!(std::panic::catch_unwind(|| net.evaluate_scalar(0, &bad_idx, [0; 3])).is_err());
    assert!(std::panic::catch_unwind(|| ord16.evaluate(36, &bad_idx, [0; 3])).is_err());
    assert!(std::panic::catch_unwind(|| ord16.evaluate_scalar(36, &bad_idx, [0; 3])).is_err());
}
