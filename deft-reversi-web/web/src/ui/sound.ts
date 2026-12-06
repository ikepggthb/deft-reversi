// 効果音。デスクトップ版の services/audio.rs と同じく、指数減衰するサイン波を合成して鳴らす（音声ファイルは使わない）。

import type { Sound } from '../app/effects';

type F32 = Float32Array<ArrayBuffer>;

const RATE = 44100;

let context: AudioContext | null = null;
const buffers = new Map<Sound, AudioBuffer>();

/** 指数減衰するサイン波。decay は振幅が約 1/3 になるまでの秒数。 */
function tone(frequency: number, length: number, decay: number, amplitude: number): F32 {
  const out = new Float32Array(Math.floor(length * RATE));
  for (let i = 0; i < out.length; i++) {
    const t = i / RATE;
    // 先頭 2 ms をフェードインしてクリック音を防ぐ。
    const rise = Math.min(1, t / 0.002);
    out[i] = amplitude * rise * Math.exp(-t / decay) * Math.sin(2 * Math.PI * frequency * t);
  }
  return out;
}

function mix(out: F32, at: number, sound: F32): F32 {
  const start = Math.floor(at * RATE);
  const result = out.length < start + sound.length ? new Float32Array(start + sound.length) : out;
  if (result !== out) result.set(out);
  for (let i = 0; i < sound.length; i++) result[start + i] += sound[i];
  return result;
}

function samples(sound: Sound): F32 {
  switch (sound) {
    case 'place':
      return mix(tone(180, 0.09, 0.018, 0.55), 0, tone(540, 0.04, 0.006, 0.25));
    case 'pass':
      return mix(tone(660, 0.16, 0.06, 0.18), 0.11, tone(495, 0.2, 0.07, 0.18));
    case 'gameOver': {
      let out = new Float32Array(0);
      [523.25, 659.25, 783.99].forEach((f, i) => (out = mix(out, i * 0.12, tone(f, 0.5, 0.18, 0.16))));
      return out;
    }
  }
}

/** 効果音を鳴らす。volume は 0..1。ブラウザが音を出せなければ何もしない。 */
export function play(sound: Sound, volume: number): void {
  try {
    context ??= new AudioContext({ sampleRate: RATE });
    if (context.state === 'suspended') void context.resume();
    let buffer = buffers.get(sound);
    if (!buffer) {
      const data = samples(sound);
      buffer = context.createBuffer(1, data.length, RATE);
      buffer.copyToChannel(data, 0);
      buffers.set(sound, buffer);
    }
    const source = context.createBufferSource();
    const gain = context.createGain();
    gain.gain.value = Math.max(0, Math.min(1, volume));
    source.buffer = buffer;
    source.connect(gain).connect(context.destination);
    source.start();
  } catch {
    // 音を出せない環境では黙って続ける。
  }
}
