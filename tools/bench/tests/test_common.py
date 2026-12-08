"""外部エンジンを必要としない bench 共通ヘルパーの単体テスト。

実行方法:
  python3 -m unittest discover -s tools/bench/tests
"""
import contextlib
import io
import random
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import clock_match  # noqa: E402
import match as match_bench  # noqa: E402
from common import POSITIONS, Deft, DEFAULTS, empties, engine, fetch_xot, paths, read_answers  # noqa: E402


class Common(unittest.TestCase):
    """common.py のパス解決・局面読み込み・エンジン設定・CLI 呼び出しを検証するテスト群。"""

    def test_fixed_depth_is_symmetric_and_ignores_level_endgame_override(self):
        with patch.dict("os.environ", {"DEFT_ENDGAME": "100:20", "OPP_MODEL": "/tmp/model"}), patch.object(match_bench, "Gtp") as gtp:
            for kind in ("deft", "deft-opp"):
                match_bench.engine(kind, "depth5", 0)
                argv = gtp.call_args.args[0]
                self.assertEqual(argv[argv.index("--depth") + 1], "5")
                self.assertNotIn("--endgame", argv)
                self.assertNotIn("--level", argv)

    def test_deft_opp_uses_opponent_model_and_time_limit(self):
        with patch.dict("os.environ", {"OPP_MODEL": "/tmp/model"}), patch.object(match_bench, "Gtp") as gtp:
            match_bench.engine("deft-opp", "time1:1.45", 0)
            argv = gtp.call_args.args[0]
            self.assertEqual(argv[argv.index("--model") + 1], "/tmp/model")
            self.assertEqual(argv[argv.index("--game-ms") + 1], "1000")

    def test_match_worker_failure_is_not_reported_as_a_complete_match(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"XOT": "", "XOT_FIRST": ""}), patch.object(match_bench, "engine", side_effect=RuntimeError("test engine failure")), patch.object(sys, "argv", ["match.py", "deft", "depth5", "1", str(Path(directory) / "match.tsv")]):
            with self.assertRaisesRegex(RuntimeError, "match worker failed"):
                match_bench.main()

    def test_answers_are_the_best_scores(self):
        """正解付き .obf から最善手スコアと空きマス数を正しく読み取れることを確認する。"""
        positions = read_answers(POSITIONS / "ffo40-59.obf")
        self.assertEqual(len(positions), 20)
        self.assertEqual(positions[0][1], 38)
        self.assertEqual(positions[1][1], 0)
        self.assertEqual(empties(positions[0][0]), 20)

    def test_answers_without_scores(self):
        """スコア記載のない .obf 行ではスコアが None になることを確認する。"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.obf"
            p.write_text("# comment\n" + "-" * 64 + " X\n")
            self.assertEqual(read_answers(p), [("-" * 64 + " X", None)])

    def test_deft_settings(self):
        """Deft 構成文字列の解析、未知キーの拒否、および engine() の振り分けを確認する。"""
        tools = {k: Path("/x") / k for k in DEFAULTS}
        d = Deft("new:solve=/tmp/s,model=/tmp/m,tt=64,DEFT_X=1", tools)
        self.assertEqual((d.name, d.solve, d.model, d.tt, d.env), ("new", Path("/tmp/s"), Path("/tmp/m"), 64, {"DEFT_X": "1"}))
        self.assertEqual(Deft("base", tools).solve, tools["solve"])
        with self.assertRaises(SystemExit):
            Deft("bad:depth=3", tools)
        self.assertEqual(engine("edax", tools).binary, tools["edax"])
        extra = {**tools, "edax-4.7": Path("/e47"), "egaroucid-old": Path("/eo")}
        self.assertEqual((engine("edax-4.7", extra).name, engine("edax-4.7", extra).binary), ("edax-4.7", Path("/e47")))
        self.assertEqual(engine("egaroucid-old", extra).kind, "egaroucid")
        self.assertEqual(engine("edax-4.7", tools).kind, "deft")

    def test_searches_use_the_cli_and_keep_machine_results(self):
        """solve_file が正しい CLI 引数を組み立て、TSV の高精度な値とバージョン表示を保持することを確認する。"""
        tools = {k: Path("/x") / k for k in DEFAULTS}
        cli = Deft("cli", tools)
        output = "position\tscore\taction\tmode\tdepth\tnodes\tseconds\tstop\n1\t38\tA2\tExact\t20\t42\t0.123456789\tCompleted\n"
        versions = "Versions: CLI 1.0.0-dev.1 | Engine 2.0.0-dev.1 | Book library 1.0.0-dev.1"
        diagnostics = io.StringIO()
        for goal, flags in [("exact", ["--exact"]), ("level18", ["--level", "18"]), ("12", ["--depth", "12"])]:
            with self.subTest(goal=goal), patch(
                "common.subprocess.run", return_value=SimpleNamespace(stdout=output, stderr=versions+"\n")
            ) as run, contextlib.redirect_stderr(diagnostics):
                rows = cli.solve_file(Path("case.obf"), goal, 4, "0,2,4,6")
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[:5], ["taskset", "-c", "0,2,4,6", "/x/solve", "solve"])
                self.assertTrue(Path(cmd[5]).is_absolute())
                self.assertEqual(cmd[6:], ["--model", "/x/model", *flags, "--threads", "4", "--tt-mib", "256", "--tsv"])
                self.assertEqual(rows[0]["seconds"], "0.123456789")
                self.assertEqual(rows[0]["stop"], "Completed")
        self.assertEqual(diagnostics.getvalue(), f"cli: {versions}\n")

    def test_paths_are_absolute(self):
        """paths() が返す全パスが絶対パスであることを確認する。"""
        self.assertTrue(all(p.is_absolute() for p in paths().values()))

    def test_xot_is_fetched_once_and_checked(self):
        """XOT の開局リストは手元になければ取得し、SHA-256 が違えば保存しないことを確認する。"""
        body = b"f5d6c4d3c2b3b4b5\n"

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "xot" / "openingslarge.txt"
            with patch.object(common, "XOT_SHA256", common.hashlib.sha256(body).hexdigest()), \
                    patch.object(common.urllib.request, "urlopen", return_value=Response(body)) as get, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(fetch_xot(path), path)
                self.assertEqual(path.read_bytes(), body)
                fetch_xot(path)
                self.assertEqual(get.call_count, 1)
            other = Path(d) / "other.txt"
            with patch.object(common.urllib.request, "urlopen", return_value=Response(body)), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fetch_xot(other)
            self.assertFalse(other.exists())


class Match(unittest.TestCase):
    """match.py の開局の番号付けと集計を検証するテスト群。"""

    def setUp(self):
        with patch.object(sys, "argv", ["match.py"]):
            import match
        self.match = match

    def test_pair_interval_uses_opening_pairs(self):
        """95% 区間が開局ペアの平均を単位にし、片方しかない開局を除くことを確認する。"""
        rows = [["1", "black", "4"], ["1", "white", "2"], ["2", "black", "-2"], ["2", "white", "0"],
                ["3", "black", "10"]]
        n, mean, half = self.match.pair_interval(rows)
        self.assertEqual((n, mean), (2, 1.0))
        # ペアの平均は 3 と -1、標準偏差 2√2、t(1) の近似値に √2 を掛けて 2 で割る。
        self.assertAlmostEqual(half, self.match.t975(1) * 2 * 2 ** 0.5 / 2 ** 0.5)
        self.assertAlmostEqual(self.match.t975(30), 2.0423, places=3)

    def test_numbered_xot_is_shuffled_and_symmetry_free(self):
        """番号付きの一覧が、シード 20261120 の並べ替えと、対称形の重複の除去で作られることを確認する。"""
        lines = ["f5d6c3d3", "f5f4e3f6", "f5f6e6f4", "e6f4c3c4", "f5d6c5f4"]  # 4 行目は 1 行目を転置したもの
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "xot.txt"
            p.write_text("\n".join(lines) + "\n")
            numbered = self.match.xot_numbered(p)
        shuffled = list(lines)
        random.Random(20261120).shuffle(shuffled)
        later = max(shuffled.index(lines[0]), shuffled.index(lines[3]))
        as_moves = lambda l: [self.match.square(l[k:k + 2]) for k in range(0, len(l), 2)]
        expected = [as_moves(l) for i, l in enumerate(shuffled) if i != later]
        self.assertEqual(numbered, expected)


class ClockMatch(unittest.TestCase):
    """clock_match.py の時計と終局の判定を、偽のエンジンで検証するテスト群。"""

    class Fake:
        """最初の合法手を、指定した秒数だけ待ってから返す偽のエンジン。"""

        def __init__(self, delay=0.0):
            self.delay, self.seen = delay, []

        def move(self, p, o, black, remaining_ms, sent=None):
            self.seen.append(remaining_ms)
            time.sleep(self.delay)
            m = clock_match.moves(p, o)
            return (m & -m).bit_length() - 1

        def opponent_moved(self, black, sq):
            pass

        def close(self):
            pass

    def play(self, deft, opp, seconds, deft_black=True):
        with patch.object(clock_match, "Deft", lambda cpu: deft), \
                patch.object(clock_match, "opponent", lambda key, cpu, s: opp):
            return clock_match.play_game("edax", 0, seconds, [], deft_black)

    def test_finished_game_is_scored_from_deft(self):
        """時間切れのない対局では、両者の消費時間と Deft から見た石差を返すことを確認する。"""
        deft, opp = self.Fake(), self.Fake()
        diff, ds, os_, timeout, record = self.play(deft, opp, 60)
        self.assertEqual(timeout, "")
        self.assertEqual(len(record) % 2, 0)
        self.assertTrue(-64 <= diff <= 64 and 0 <= ds < 60 and 0 <= os_ < 60)
        self.assertEqual(deft.seen[0], 60000)

    def test_running_out_of_time_loses_by_64(self):
        """残り時間を使い切った側が、相手から見て +64 で負けることを確認する。"""
        diff, _, _, timeout, _ = self.play(self.Fake(), self.Fake(delay=0.05), 0.02)
        self.assertEqual((timeout, diff), ("opp", 64))
        diff, _, _, timeout, _ = self.play(self.Fake(delay=0.05), self.Fake(), 0.02)
        self.assertEqual((timeout, diff), ("deft", -64))


if __name__ == "__main__":
    unittest.main()
