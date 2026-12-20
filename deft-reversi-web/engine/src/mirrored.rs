//! 鏡像で重複する行を省いたモデル形式（DPRM）。Web 版で配るファイルを小さくするためのものです。
//!
//! 学習ではパターンの状態とその左右反転で重みを共有するので（[`mirror_weights`]）、DPR2 のパターン重み表と
//! 補助ニューラルネットの埋め込み表では、鏡像どうしの行が必ず同じ値になります。
//! DPRM はその各組のうちインデックスが小さいほうの行だけを持ちます。それ以外の並びは DPR2 と同じで、
//! 先頭のマジックナンバーだけが `DPRM` です。v4 のモデル（179 MB）は約 90 MB になります。
//!
//! [`compact`] で DPR2 から作り、読み込むときは [`Expand`] が DPR2 の並びへ戻しながら読みます。
use crate::{
    evaluation::{
        MOBILITY_WEIGHT_COUNT, PEN_DIM, PEN_HIDDEN, PEN_INPUTS, PEN1_INPUTS, PHASE_COUNT,
        mirror_weights,
    },
    model::invalid_data,
};
use std::io::{self, Read};

/// DPRM のマジックナンバーです。続くバージョン番号は元の DPR2 と同じです。
pub(crate) const MAGIC: &[u8; 4] = b"DPRM";

/// ヘッダより後ろの並びの一区切りです。
#[derive(Clone, Copy)]
enum Segment {
    /// そのまま写すバイト数です。
    Copy(usize),
    /// パターン状態ごとに `row` バイトの行が並ぶ表です。DPRM では鏡像の重複を省きます。
    Table { row: usize },
}

/// DPR2 バージョン `version` の、ヘッダから較正データの手前までの並びです（`model.rs` のレイアウトを参照）。
fn layout(version: u32) -> Vec<Segment> {
    let mut segments = Vec::new();
    for _ in 0..PHASE_COUNT {
        // パターン重み（i16）、続いてモビリティ重みとバイアス。
        segments.push(Segment::Table { row: 2 });
        segments.push(Segment::Copy((MOBILITY_WEIGHT_COUNT + 1) * 2));
    }
    if version >= 3 {
        let inputs = if version == 4 {
            PEN_INPUTS
        } else {
            PEN1_INPUTS
        };
        segments.push(Segment::Copy(4));
        for _ in 0..PHASE_COUNT {
            // 埋め込み（i8 × PEN_DIM）、続いて隠れ層の重み（i8）と、バイアスと出力の重み（i32）。
            segments.push(Segment::Table { row: PEN_DIM });
            segments.push(Segment::Copy(
                inputs * PEN_HIDDEN + (2 * PEN_HIDDEN + 1) * 4,
            ));
        }
    }
    segments
}

/// 鏡像の組と、DPR2 の各行が DPRM の何行目に当たるかです。
struct Rows {
    mirror: Vec<u32>,
    /// `source[i]` は、DPR2 の `i` 行目の値を持つ DPRM の行です。
    source: Vec<u32>,
    /// DPRM の表の行数です。
    kept: usize,
}

impl Rows {
    fn new() -> Self {
        let mirror = mirror_weights();
        let mut source = vec![0; mirror.len()];
        let mut kept = 0;
        for (i, &m) in mirror.iter().enumerate() {
            if i as u32 <= m {
                source[i] = kept as u32;
                kept += 1;
            }
        }
        // 鏡像は対合なので、`m < i` なら `m` は残した行です。
        for (i, &m) in mirror.iter().enumerate() {
            if m < i as u32 {
                source[i] = source[m as usize];
            }
        }
        Self {
            mirror,
            source,
            kept,
        }
    }
}

fn split(bytes: &[u8], n: usize) -> io::Result<(&[u8], &[u8])> {
    bytes
        .split_at_checked(n)
        .ok_or_else(|| invalid_data("truncated model data"))
}

/// DPR2 のバイト列から DPRM を作ります。鏡像どうしの行が違えば、情報が失われるのでエラーにします。
pub fn compact(dpr2: &[u8]) -> io::Result<Vec<u8>> {
    let (header, mut body) = split(dpr2, 8)?;
    if &header[..4] != b"DPR2" {
        return Err(invalid_data("not a DPR2 model"));
    }
    let version = u32::from_le_bytes(header[4..].try_into().unwrap());
    if !matches!(version, 1..=4) {
        return Err(invalid_data(format!("unsupported DPR2 version {version}")));
    }
    let rows = Rows::new();
    let mut out = Vec::with_capacity(dpr2.len() / 2 + dpr2.len() / 64);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&header[4..]);
    for segment in layout(version) {
        match segment {
            Segment::Copy(n) => {
                let (head, rest) = split(body, n)?;
                out.extend_from_slice(head);
                body = rest;
            }
            Segment::Table { row } => {
                let (table, rest) = split(body, rows.mirror.len() * row)?;
                body = rest;
                let line = |i: usize| &table[i * row..][..row];
                for (i, &m) in rows.mirror.iter().enumerate() {
                    if i as u32 <= m {
                        out.extend_from_slice(line(i));
                    } else if line(i) != line(m as usize) {
                        return Err(invalid_data(format!(
                            "weight {i} differs from its mirror image {m}"
                        )));
                    }
                }
            }
        }
    }
    // 残りは較正データです。
    out.extend_from_slice(body);
    Ok(out)
}

/// DPRM のヘッダより後ろを読みながら、DPR2 の並びに戻して返すリーダーです。
///
/// 表を 1 つずつ戻すので、全体を展開したバイト列を持たずに済みます。
pub(crate) struct Expand<R> {
    input: R,
    rows: Rows,
    segments: std::vec::IntoIter<Segment>,
    /// 戻した区切りと、そのうち返し終えた位置です。
    buffer: Vec<u8>,
    position: usize,
    /// DPRM の表を読む場所です。
    table: Vec<u8>,
}

impl<R: Read> Expand<R> {
    /// `input` はヘッダ（8 バイト）を読み終えた位置にあるものとします。
    pub(crate) fn new(input: R, version: u32) -> Self {
        Self {
            input,
            rows: Rows::new(),
            segments: layout(version).into_iter(),
            buffer: Vec::new(),
            position: 0,
            table: Vec::new(),
        }
    }
}

impl<R: Read> Read for Expand<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        while self.position == self.buffer.len() {
            self.position = 0;
            self.buffer.clear();
            match self.segments.next() {
                // 較正データはそのまま読みます。
                None => return self.input.read(out),
                Some(Segment::Copy(n)) => {
                    self.buffer.resize(n, 0);
                    self.input.read_exact(&mut self.buffer)?;
                }
                Some(Segment::Table { row }) => {
                    self.table.resize(self.rows.kept * row, 0);
                    self.input.read_exact(&mut self.table)?;
                    self.buffer.reserve(self.rows.source.len() * row);
                    for &k in &self.rows.source {
                        self.buffer
                            .extend_from_slice(&self.table[k as usize * row..][..row]);
                    }
                }
            }
        }
        let n = out.len().min(self.buffer.len() - self.position);
        out[..n].copy_from_slice(&self.buffer[self.position..][..n]);
        self.position += n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    /// 鏡像どうしが同じ値になる、でたらめな表を持つ DPR2 バージョン 4 のバイト列です。
    /// `readable` なら、表以外を 0 にしてモデルとして読めるようにします（較正データなし）。
    /// そうでなければ表以外もでたらめにし、較正データの代わりの末尾を付けます。
    fn symmetric_dpr2(readable: bool) -> Vec<u8> {
        let rows = Rows::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        let mut bytes = b"DPR2\x04\x00\x00\x00".to_vec();
        for segment in layout(4) {
            match segment {
                Segment::Copy(4) if readable => bytes.extend_from_slice(b"PEN2"),
                Segment::Copy(n) if readable => bytes.resize(bytes.len() + n, 0),
                Segment::Copy(n) => bytes.extend((0..n).map(|_| next())),
                Segment::Table { row } => {
                    let start = bytes.len();
                    for (i, &m) in rows.mirror.iter().enumerate() {
                        if i as u32 <= m {
                            bytes.extend((0..row).map(|_| next()));
                        } else {
                            let from = start + m as usize * row;
                            bytes.extend_from_within(from..from + row);
                        }
                    }
                }
            }
        }
        if !readable {
            bytes.extend_from_slice(b"tail");
        }
        bytes
    }

    #[test]
    fn expanding_gives_back_the_same_bytes() {
        let dpr2 = symmetric_dpr2(false);
        let dprm = compact(&dpr2).unwrap();
        assert_eq!(&dprm[..4], MAGIC);
        // 自分自身が鏡像の行も残るので、ちょうど半分よりは少し大きくなります。
        // wasm32 の usize ではあふれるので u64 で比べます。
        assert!(dprm.len() as u64 * 100 < dpr2.len() as u64 * 52);
        // 小さく区切って読んでも同じになることを、読んだ分ずつ確かめます（wasm でもメモリが足りるように）。
        let mut reader = Expand::new(&dprm[8..], 4);
        let mut chunk = [0; 1000];
        let mut position = 8;
        loop {
            let n = reader.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            assert!(
                chunk[..n] == dpr2[position..position + n],
                "at byte {position}"
            );
            position += n;
        }
        assert_eq!(position, dpr2.len());
    }

    #[test]
    fn rows_that_differ_from_their_mirror_are_refused() {
        let mut dpr2 = symmetric_dpr2(false);
        let rows = Rows::new();
        let i = rows
            .mirror
            .iter()
            .enumerate()
            .find(|&(i, &m)| m < i as u32)
            .unwrap()
            .0;
        dpr2[8 + 2 * i] ^= 1;
        assert!(compact(&dpr2).is_err());
    }

    #[test]
    fn a_model_reads_the_same_from_either_format() {
        let dpr2 = symmetric_dpr2(true);
        let dprm = compact(&dpr2).unwrap();
        let written = |bytes: &[u8]| {
            let mut out = Vec::new();
            Model::from_bytes(bytes)
                .unwrap()
                .write_to(&mut out)
                .unwrap();
            out
        };
        assert!(written(&dprm) == written(&dpr2));
    }
}
