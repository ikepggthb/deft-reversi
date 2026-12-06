// ビルド時に決まる値。

/** アプリの版（package.json の version）。 */
export const APP_VERSION: string = __APP_VERSION__;

/** 評価関数の URL。ビルド時に VITE_MODEL_URL で変えられる（ページからの相対 URL か絶対 URL）。 */
export const MODEL_URL: string = import.meta.env.VITE_MODEL_URL ?? 'models/deft-eval-v4.dpr2.gz';

/** 棋譜ファイルに書く評価関数の名前。 */
export const MODEL_NAME = 'deft-eval-v4.dpr2';
