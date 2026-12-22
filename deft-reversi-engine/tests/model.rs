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
    assert!(PatternModel::new(Vec::new()).is_err());
    assert!(PatternPhase::new(Vec::new(), [0; 128], 0).is_err());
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

fn pen_phase(hidden_bias: i32, output_bias: i32) -> Result<PenPhase, &'static str> {
    PenPhase::new(
        vec![[1; PEN_DIM]; PATTERN_WEIGHT_COUNT],
        &[[1; PEN_INPUTS]; PEN_HIDDEN],
        [hidden_bias; PEN_HIDDEN],
        [3; PEN_HIDDEN],
        output_bias,
    )
}

#[test]
fn pen_biases_beyond_the_limit_are_rejected() {
    let limit = 1 << 24;
    assert!(pen_phase(limit, -limit).is_ok());
    assert!(pen_phase(limit + 1, 0).is_err());
    assert!(pen_phase(0, -limit - 1).is_err());
    assert!(pen_phase(i32::MIN, 0).is_err());
    assert!(pen_phase(0, i32::MAX).is_err());
}

#[test]
fn evaluation_model_output_includes_the_networks() {
    let linear = PatternModel::zero();
    let pen = |bias| {
        linear
            .clone()
            .with_pen(vec![pen_phase(0, bias).unwrap(); PHASE_COUNT])
            .unwrap()
    };
    let identity = |pattern: PatternModel| {
        let model = Model::from_pattern(pattern)
            .with_calibration(legacy_main_rules(), ProbCutSigmas::NORMAL)
            .unwrap();
        let engine = Engine::new(model, EngineOptions::default().tt_mib(1)).unwrap();
        let mut out = Vec::new();
        engine.write_evaluation_model(&mut out).unwrap();
        out
    };
    let (plain, with_pen, other_pen) =
        (identity(linear.clone()), identity(pen(0)), identity(pen(7)));
    // Without networks the output is the linear weights, as before.
    let mut v1 = Vec::new();
    linear.write_to(&mut v1).unwrap();
    assert_eq!(plain, v1);
    // Networks are part of the evaluation, so they change the output.
    assert_ne!(plain, with_pen);
    assert_ne!(with_pen, other_pen);
    // The output is a model file without a calibration.
    let read = Model::from_bytes(&with_pen).unwrap();
    assert!(!read.has_calibration());
    let board = Board::new();
    assert_eq!(read.pattern().evaluate(&board), pen(0).evaluate(&board));
}

/// A network whose hidden weights are 1 on the embedding and mobility
/// inputs and `board` on the disc input.
fn pen_with_board_weight(board: i8) -> PenPhase {
    let mut hidden = [[1i8; PEN_INPUTS]; PEN_HIDDEN];
    for row in &mut hidden {
        row[PEN_INPUTS - 1..].fill(board);
    }
    let embeddings = (0..PATTERN_WEIGHT_COUNT)
        .map(|i| std::array::from_fn(|d| ((i * 7 + d * 13) % 41) as i8 - 8))
        .collect();
    PenPhase::new(
        embeddings,
        &hidden,
        [-2000; PEN_HIDDEN],
        [300; PEN_HIDDEN],
        5,
    )
    .unwrap()
}

#[test]
fn pen1_and_pen2_networks_round_trip_in_their_versions() {
    let boards = {
        let mut boards = vec![Board::new()];
        let mut board = Board::new();
        while !board.is_terminal() {
            let moves = board.legal_moves();
            board = match moves.into_iter().last() {
                Some(square) => board.play(square.into()).unwrap(),
                None => board.play(Action::Pass).unwrap(),
            };
            boards.push(board);
        }
        boards
    };
    for (weight, version) in [(0i8, 3u8), (3, 4)] {
        let pattern = PatternModel::zero()
            .with_pen(vec![pen_with_board_weight(weight); PHASE_COUNT])
            .unwrap();
        let mut bytes = Vec::new();
        Model::from_pattern(pattern.clone())
            .write_to(&mut bytes)
            .unwrap();
        assert_eq!(&bytes[..8], &[b'D', b'P', b'R', b'2', version, 0, 0, 0]);
        let tag: &[u8] = if version == 3 { b"PEN1" } else { b"PEN2" };
        assert!(bytes.windows(4).any(|w| w == tag));
        let read = Model::from_bytes(&bytes).unwrap();
        let mut again = Vec::new();
        read.write_to(&mut again).unwrap();
        assert_eq!(again, bytes);
        for board in &boards {
            assert_eq!(read.pattern().evaluate(board), pattern.evaluate(board));
        }
        // A wrong tag for the version is refused.
        let at = bytes.windows(4).position(|w| w == tag).unwrap();
        let mut wrong = bytes.clone();
        wrong[at..at + 4].copy_from_slice(if version == 3 { b"PEN2" } else { b"PEN1" });
        assert!(Model::from_bytes(&wrong).is_err());
    }
    // The disc input changes the evaluation somewhere.
    let with = PatternModel::zero()
        .with_pen(vec![pen_with_board_weight(3); PHASE_COUNT])
        .unwrap();
    let without = PatternModel::zero()
        .with_pen(vec![pen_with_board_weight(0); PHASE_COUNT])
        .unwrap();
    assert!(
        boards
            .iter()
            .any(|b| with.evaluate(b) != without.evaluate(b))
    );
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
