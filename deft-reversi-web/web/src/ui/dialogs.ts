// ダイアログとファイルメニュー。デスクトップ版の ui/new_game.rs、ui/settings_view.rs、ui/files.rs、
// ui/record_io.rs、ui/ai_log.rs に当たる。

import { newGameInfo, isLoadError, loadErrorText } from '../game/record';
import { History, parseTranscript } from '../game/history';
import { MOVE_TIMES_MS, PRESET_KEYS, presetLevel, type Player } from '../game/players';
import { BLACK, WHITE, moveName, type Side } from '../game/rules';
import { nodesText, pvTail, readingText, signed, strengthLabel } from './format';
import { button, div, h, span, type Child } from './h';
import { s } from './i18n';
import { levelChart } from './level-chart';
import { moveNumber } from './panels';
import type { App } from './root';
import { APP_VERSION, MODEL_NAME } from '../config';
import { LOGICAL_CPUS, TT_SIZES_MIB, type SideForm } from './settings';
import { deleteGame, listGames, loadGame, type GameSummary } from './storage';
import { caption, dialogBox, disc, formRow, heading, link, plainButton, primary, segmented, stepper, toggle } from './widgets';

export type Dialog = 'newGame' | 'settings' | 'games' | 'enterRecord' | 'aiLog';

export function renderDialog(app: App, dialog: Dialog): HTMLElement {
  switch (dialog) {
    case 'newGame':
      return renderNewGame(app);
    case 'settings':
      return renderSettings(app);
    case 'games':
      return renderGames(app);
    case 'enterRecord':
      return renderRecordInput(app);
    case 'aiLog':
      return renderAiLog(app);
  }
}

// ---- ファイルメニュー ----

export function renderFileMenu(app: App): HTMLElement {
  const t = s();
  const close = () => {
    app.menuOpen = false;
    app.render();
  };
  const item = (label: string, shortcut: string, onClick: () => void) =>
    button({ class: 'menu-item', onClick }, span({ class: 'grow' }, label), span({ class: 'menu-shortcut' }, shortcut));
  return div(
    { class: 'menu-backdrop', key: 'menu', onPointerDown: (e: Event) => e.target === e.currentTarget && close() },
    div(
      { class: 'menu', role: 'menu' },
      item(t.open, 'Ctrl+O', () => app.openFile()),
      item(t.export, 'Ctrl+Shift+S', () => app.exportFile()),
      div({ class: 'menu-rule' }),
      item(t.copyRecord, 'Ctrl+C', () => app.copyRecord()),
      item(t.enterRecord, 'Ctrl+V', () => app.enterRecord()),
      div({ class: 'menu-rule' }),
      item(t.games, '', () => app.openDialog('games')),
    ),
  );
}

// ---- 新規対局 ----

function renderNewGame(app: App): HTMLElement {
  const t = s();
  const form = app.settings.newGame;
  const current = app.controller.history.current();
  const start = segmented([
    { label: t.initialPosition, on: !form.fromCurrent, onClick: () => app.update((st) => (st.newGame.fromCurrent = false)) },
    { label: t.currentPosition(moveNumber(current)), on: form.fromCurrent, onClick: () => app.update((st) => (st.newGame.fromCurrent = true)) },
  ]);
  const manual = ([BLACK, WHITE] as Side[]).filter((side) => {
    const f = form.sides[side === BLACK ? 0 : 1];
    return f.ai && f.choice.kind === 'manual';
  });
  return dialogBox(
    594,
    t.newGame,
    () => app.closeDialog(),
    div({ class: 'sides' }, renderSide(app, BLACK), renderSide(app, WHITE)),
    manual.map((side) => renderManual(app, side)),
    div({ class: 'start-row' }, div({ class: 'secondary' }, t.startPosition), start),
    div({ class: 'dialog-footer' }, div({ class: 'grow' }), link(t.cancel, () => app.closeDialog()), primary(t.startGame, () => app.startNewGame())),
  );
}

function renderSide(app: App, side: Side): HTMLElement {
  const t = s();
  const i = side === BLACK ? 0 : 1;
  const form = app.settings.newGame.sides[i];
  const set = (change: (f: SideForm) => void) => app.update((st) => change(st.newGame.sides[i]));
  const header = div(
    { class: 'side-header' },
    disc(16, side),
    div({ class: 'strong' }, t.colorName(side)),
    side === BLACK ? caption(t.firstPlayer) : null,
    div({ class: 'grow' }),
    side === BLACK
      ? link(`⇄ ${t.swap}`, () =>
          app.update((st) => {
            st.newGame.sides = [st.newGame.sides[1], st.newGame.sides[0]];
          }),
        )
      : null,
  );
  const kind = segmented([
    { label: t.human, on: !form.ai, onClick: () => set((f) => (f.ai = false)) },
    { label: t.ai, on: form.ai, onClick: () => set((f) => (f.ai = true)) },
  ]);
  let choices: Child = null;
  if (form.ai) {
    const summary = form.mode === 'level' ? `Lv ${form.level}` : t.seconds(MOVE_TIMES_MS[form.time] / 1000);
    const rows: [boolean, string, string, () => void][] = [
      ...PRESET_KEYS.map(
        (key) =>
          [form.choice.kind === 'preset' && form.choice.preset === key, t.preset(key), `Lv ${presetLevel(key)}`, () => set((f) => (f.choice = { kind: 'preset', preset: key }))] as [
            boolean,
            string,
            string,
            () => void,
          ],
      ),
      [form.choice.kind === 'manual', t.manual, summary, () => set((f) => (f.choice = { kind: 'manual' }))],
    ];
    choices = div(
      { class: 'choices', role: 'radiogroup' },
      rows.map(([on, name, detail, onClick]) =>
        button({ class: ['choice', on && 'on'], role: 'radio', 'aria-checked': String(on), onClick }, span({ class: 'choice-mark' }), span({ class: 'grow' }, name), span({ class: 'caption' }, detail)),
      ),
    );
  }
  return div({ class: 'side' }, header, kind, choices);
}

function renderManual(app: App, side: Side): HTMLElement {
  const t = s();
  const i = side === BLACK ? 0 : 1;
  const form = app.settings.newGame.sides[i];
  const set = (change: (f: SideForm) => void) => app.update((st) => change(st.newGame.sides[i]));
  const bump = (delta: number) => set((f) => (f.level = Math.max(1, Math.min(60, f.level + delta))));
  const mode = segmented([
    { label: t.byLevel, on: form.mode === 'level', onClick: () => set((f) => (f.mode = 'level')) },
    { label: t.byTime, on: form.mode === 'time', onClick: () => set((f) => (f.mode = 'time')) },
  ]);
  const body =
    form.mode === 'level'
      ? div(
          null,
          div({ class: 'level-controls' }, stepper(`Lv ${form.level}`, () => bump(-1), () => bump(1)), link('−5', () => bump(-5)), link('+5', () => bump(5))),
          levelChart(app.levels?.[form.level - 1], 500),
        )
      : div(
          { class: 'time-controls' },
          div(null, segmented(MOVE_TIMES_MS.map((ms, k) => ({ label: t.seconds(ms / 1000), on: form.time === k, onClick: () => set((f) => (f.time = k)) })))),
          caption(t.timeNote),
        );
  return div({ class: 'manual' }, div({ class: 'manual-header' }, div({ class: 'strong' }, t.manualTitle(t.colorName(side))), mode), body);
}

// ---- 設定 ----

function renderSettings(app: App): HTMLElement {
  const t = s();
  const st = app.settings;
  const info = app.engineInfo;
  const label = 150;
  const group = (title: string, ...rows: Child[]) => div({ class: 'settings-group' }, heading(title, { class: 'group-title' }), rows);
  const level = st.analysis.level;
  const bumpLevel = (d: number) => {
    app.update((x) => (x.analysis = { ...x.analysis, level: Math.max(1, Math.min(60, x.analysis.level + d)) }));
    app.run({ type: 'setAnalysisSettings', settings: app.settings.analysis });
  };
  /** 置換表の大きさとスレッド数を変え、エンジンを組み直す。 */
  const setResources = (ttMib: number, threads: number) => {
    if (ttMib === app.settings.ttMib && threads === app.settings.threads) return;
    app.update((x) => {
      x.ttMib = ttMib;
      x.threads = threads;
    });
    app.run({ type: 'setResources', ttMib, threads });
  };
  const threaded = info?.threaded ?? false;
  const bumpThreshold = (d: number) => {
    app.update((x) => (x.analysis = { ...x.analysis, lossThreshold: Math.max(1, Math.min(64, x.analysis.lossThreshold + d)) }));
    app.run({ type: 'setAnalysisSettings', settings: app.settings.analysis });
  };
  return dialogBox(
    640,
    t.settings,
    () => app.closeDialog(),
    group(
      t.boardGroup,
      formRow(label, t.legalMoves, toggle(t.show, t.hide, st.showLegalMoves, (v) => app.update((x) => (x.showLegalMoves = v)))),
      formRow(label, t.candidateValues, toggle(t.show, t.hide, st.candidateValues, (v) => app.update((x) => (x.candidateValues = v)))),
      formRow(
        label,
        t.flipAnimation,
        segmented(
          (['normal', 'short', 'off'] as const).map((a) => ({
            label: { normal: t.animationNormal, short: t.animationShort, off: t.animationOff }[a],
            on: st.animation === a,
            onClick: () => app.update((x) => (x.animation = a)),
          })),
        ),
      ),
      formRow(
        label,
        t.sound,
        div(
          { class: 'row-controls' },
          toggle(t.on, t.off, st.sound, (v) => app.update((x) => (x.sound = v))),
          st.sound
            ? stepper(
                `${st.volume}%`,
                () => app.update((x) => (x.volume = Math.max(0, x.volume - 10))),
                () => app.update((x) => (x.volume = Math.min(100, x.volume + 10))),
              )
            : null,
        ),
      ),
    ),
    group(
      t.analysis,
      formRow(label, t.analysisLevel, div({ class: 'row-controls' }, stepper(`Lv ${level}`, () => bumpLevel(-1), () => bumpLevel(1)), link('−5', () => bumpLevel(-5)), link('+5', () => bumpLevel(5)))),
      div({ class: 'form-indent', style: { '--indent': `${label + 12}px` } }, levelChart(app.levels?.[level - 1], 420)),
      formRow(label, t.lossThreshold, stepper(String(st.analysis.lossThreshold), () => bumpThreshold(-1), () => bumpThreshold(1)), t.discsOrMore),
    ),
    group(
      t.appearance,
      formRow(
        label,
        t.theme,
        segmented(
          (['system', 'light', 'dark'] as const).map((m) => ({
            label: { system: t.themeSystem, light: t.themeLight, dark: t.themeDark }[m],
            on: st.theme === m,
            onClick: () => {
              app.settings.theme = m;
              app.applyTheme();
            },
          })),
        ),
      ),
      formRow(
        label,
        t.language,
        segmented([
          { label: '日本語', on: st.lang === 'ja', onClick: () => app.update((x) => (x.lang = 'ja')) },
          { label: 'English', on: st.lang === 'en', onClick: () => app.update((x) => (x.lang = 'en')) },
        ]),
      ),
    ),
    group(
      t.engineGroup,
      threaded
        ? formRow(
            label,
            t.threads,
            stepper(
              String(st.threads),
              () => setResources(st.ttMib, Math.max(1, st.threads - 1)),
              () => setResources(st.ttMib, Math.min(LOGICAL_CPUS, st.threads + 1)),
            ),
            t.logicalCpus(LOGICAL_CPUS),
          )
        : [formRow(label, t.threads, div({ class: 'secondary' }, '1')), caption(t.singleThread)],
      formRow(
        label,
        t.hashTable,
        segmented(
          TT_SIZES_MIB.map((mib) => ({
            label: mib >= 1024 ? `${mib / 1024} GiB` : `${mib} MiB`,
            on: st.ttMib === mib,
            onClick: () => setResources(mib, st.threads),
          })),
          { class: 'segmented-grid' },
        ),
      ),
      !app.engine.canInterrupt ? caption(t.interruptOff) : null,
    ),
    group(
      t.versionGroup,
      formRow(label, t.versionApp, div({ class: 'secondary' }, t.version(APP_VERSION))),
      formRow(
        label,
        t.engineGroup,
        div({ class: 'secondary' }, info ? `${info.engineVersion} · ${t.searchRevision(info.searchRevision)}` : t.versionNotLoaded),
      ),
      formRow(
        label,
        t.versionModel,
        info
          ? div({ class: 'version-model' }, div(null, `${MODEL_NAME} · ${(info.modelBytes / 1e6).toFixed(1)} MB`), caption(t.modelFormat(info.modelFormat, info.calibrated)))
          : div({ class: 'secondary' }, t.versionNotLoaded),
      ),
    ),
    div({ class: 'dialog-footer' }, caption(t.autosaveNote), div({ class: 'grow' }), plainButton(t.close, () => app.closeDialog())),
  );
}

// ---- 対局一覧 ----

function localTime(rfc3339: string): string {
  const date = new Date(rfc3339);
  if (Number.isNaN(date.getTime())) return rfc3339;
  const p = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${p(date.getMonth() + 1)}-${p(date.getDate())} ${p(date.getHours())}:${p(date.getMinutes())}`;
}

function renderGames(app: App): HTMLElement {
  const t = s();
  const state = app.dialogState as { games?: GameSummary[]; deletePending?: string | null };
  state.games ??= listGames();
  const games = state.games;
  const name = (player: Player) => (player.kind === 'human' ? t.human : `${t.ai} ${strengthLabel(player.strength)}`);
  const currentId = app.controller.game.id;
  const rows: Child =
    games.length === 0
      ? div({ class: 'empty caption' }, t.noGames)
      : games.map((game) => {
          const pending = state.deletePending === game.id;
          const isCurrent = game.id === currentId;
          return div(
            { class: ['game-row', isCurrent && 'current'], key: game.id },
            button(
              {
                class: 'game-open',
                onClick: () => {
                  const parsed = loadGame(game.id);
                  if (isLoadError(parsed)) {
                    app.notice = t.loadFailed(loadErrorText(parsed));
                    app.closeDialog();
                    return;
                  }
                  app.dialog = null;
                  app.run({ type: 'load', game: parsed.loaded });
                },
              },
              span({ class: 'game-when' }, localTime(game.updatedAt)),
              span({ class: 'grow game-players' }, `${name(game.players[0])} – ${name(game.players[1])}`),
              span({ class: 'game-moves caption' }, t.moves(game.moves)),
              span({ class: 'game-result' }, game.outcome ? `${game.outcome[0]} – ${game.outcome[1]}` : t.inProgress),
            ),
            div(
              { class: 'game-delete' },
              isCurrent
                ? null
                : link(pending ? t.deleteConfirm : t.delete, () => {
                    if (pending) {
                      deleteGame(game.id);
                      state.deletePending = null;
                      state.games = listGames();
                    } else {
                      state.deletePending = game.id;
                    }
                    app.render();
                  }, { class: pending ? 'danger' : '' }),
            ),
          );
        });
  return dialogBox(640, t.games, () => app.closeDialog(), div({ class: 'games' }, rows), div({ class: 'dialog-footer' }, div({ class: 'grow' }), plainButton(t.close, () => app.closeDialog())));
}

// ---- 棋譜入力 ----

/** 入力した文字列を 2 文字ずつの手に分け、打てない最初の手の位置を求める。 */
function readRecord(text: string): { moves: string[]; bad: number | null; history: History | null } {
  const chars = Array.from(text.normalize('NFKC'))
    .filter((c) => /^[0-9a-zA-Z]$/.test(c))
    .map((c) => c.toLowerCase());
  const moves: string[] = [];
  for (let i = 0; i < chars.length; i += 2) moves.push(chars.slice(i, i + 2).join(''));
  const parsed = parseTranscript(text);
  if (typeof parsed === 'number') return { moves, bad: parsed - 1, history: null };
  // 最後が 1 文字だけなら、まだ入力の途中。
  if (moves.length > 0 && moves[moves.length - 1].length < 2) return { moves, bad: null, history: null };
  return { moves, bad: null, history: parsed };
}

function renderRecordInput(app: App): HTMLElement {
  const t = s();
  const state = app.dialogState as { record?: string; confirm?: () => void };
  const text = state.record ?? '';
  const { moves, bad, history } = readRecord(text);
  const incomplete = moves.length > 0 && moves[moves.length - 1].length < 2;
  const load = () => {
    if (!history || history.actions.length === 0) return;
    app.dialog = null;
    app.run({ type: 'load', game: { game: newGameInfo(), players: app.controller.players, history } });
  };
  state.confirm = load;
  const status =
    bad !== null ? div({ class: 'notice' }, t.recordError(bad + 1)) : moves.length > 0 && !incomplete ? caption(t.moves(moves.length)) : caption(t.recordExample);
  return dialogBox(
    560,
    t.enterRecord,
    () => app.closeDialog(),
    h('textarea', {
      class: 'record-input',
      rows: 3,
      spellcheck: 'false',
      autocomplete: 'off',
      placeholder: t.recordExample,
      value: text,
      ref: (el) => {
        if (document.activeElement !== el) (el as HTMLTextAreaElement).focus();
      },
      onInput: (event: Event) => {
        state.record = (event.target as HTMLTextAreaElement).value;
        app.render();
      },
    }),
    div(
      { class: 'record-chips' },
      moves.map((m, i) => span({ class: ['chip', bad !== null && i === bad && 'bad', bad !== null && i > bad && 'after'] }, m)),
    ),
    status,
    div({ class: 'dialog-footer' }, div({ class: 'grow' }), link(t.cancel, () => app.closeDialog()), primary(t.load, load, { disabled: !history || history.actions.length === 0 })),
  );
}

// ---- AI ログ ----

function renderAiLog(app: App): HTMLElement {
  const t = s();
  const log = app.controller.aiLog;
  const header = div(
    { class: 'log-row log-header' },
    div({ class: 'log-number' }, t.logNumber),
    div({ class: 'log-color' }),
    div({ class: 'log-strength' }, t.logStrength),
    div({ class: 'log-move' }, t.logMove),
    div({ class: 'log-value' }, t.valueLabel),
    div({ class: 'log-reading' }, t.logReading),
    div({ class: 'log-time' }, t.logTime),
    div({ class: 'log-nodes' }, t.logNodes),
    div({ class: 'log-nps' }, 'NPS'),
    div({ class: 'grow' }, t.expectedLine),
  );
  const rows =
    log.length === 0
      ? [div({ class: 'empty caption' }, t.noAiMoves)]
      : log.map((entry, i) => {
          const r = entry.report;
          const seconds = r.elapsedMs / 1000;
          return div(
            { class: 'log-row', key: String(i) },
            div({ class: 'log-number muted' }, entry.number),
            div({ class: 'log-color' }, disc(12, entry.color)),
            div({ class: 'log-strength secondary' }, strengthLabel(entry.strength)),
            div({ class: 'log-move' }, moveName(entry.move)),
            div({ class: 'log-value' }, r.score === null ? '–' : signed(r.score)),
            div({ class: 'log-reading secondary' }, r.reading ? readingText(r.reading) : '–'),
            div({ class: 'log-time' }, `${seconds.toFixed(2)} s`),
            div({ class: 'log-nodes' }, r.nodes === 0 ? '–' : nodesText(r.nodes)),
            div({ class: 'log-nps' }, seconds > 0.05 ? nodesText(Math.floor(r.nodes / seconds)) : '–'),
            div({ class: 'grow secondary log-pv' }, pvTail(r.pv)),
          );
        });
  return dialogBox(
    900,
    t.aiLog,
    () => app.closeDialog(),
    div(
      { class: 'log' },
      header,
      div(
        {
          class: 'log-body',
          // 開いたときは最新の手が見えるよう、いちばん下までスクロールする。
          ref: (el) => {
            if (app.dialogState.logScrolled) return;
            app.dialogState.logScrolled = true;
            el.scrollTop = el.scrollHeight;
          },
        },
        rows,
      ),
    ),
    div({ class: 'dialog-footer' }, div({ class: 'grow' }), plainButton(t.close, () => app.closeDialog())),
  );
}
