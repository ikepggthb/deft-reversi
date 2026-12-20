// FFO 40〜59 の局面と正解（tools/bench/positions/ffo40-59.obf から写した）。
// score は手番側から見た最善の石差、moves はその石差になる手のすべて。

export interface Problem {
  number: number;
  /** Position.parse の形式（64 マスと手番）。 */
  position: string;
  score: number;
  moves: string[];
}

export const FFO: readonly Problem[] = [
  { number: 40, position: 'O--OOOOX-OOOOOOXOOXXOOOXOOXOOOXXOOOOOOXX---OOOOX----O--X-------- X', score: 38, moves: ['a2'] },
  { number: 41, position: '-OOOOO----OOOOX--OOOOOO-XXXXXOO--XXOOX--OOXOXX----OXXO---OOO--O- X', score: 0, moves: ['h4'] },
  { number: 42, position: '--OOO-------XX-OOOOOOXOO-OOOOXOOX-OOOXXO---OOXOO---OOOXO--OOOO-- X', score: 6, moves: ['g2'] },
  { number: 43, position: '--XXXXX---XXXX---OOOXX---OOXXXX--OOXXXO-OOOOXOO----XOX----XXXXX- O', score: -12, moves: ['g3', 'c7'] },
  { number: 44, position: '--O-X-O---O-XO-O-OOXXXOOOOOOXXXOOOOOXX--XXOOXO----XXXX-----XXX-- O', score: -14, moves: ['d2', 'b8'] },
  { number: 45, position: '---XXXX-X-XXXO--XXOXOO--XXXOXO--XXOXXO---OXXXOO-O-OOOO------OO-- X', score: 6, moves: ['b2'] },
  { number: 46, position: '---XXX----OOOX----OOOXX--OOOOXXX--OOOOXX--OXOXXX--XXOO---XXXX-O- X', score: -8, moves: ['b3'] },
  { number: 47, position: '-OOOOO----OOOO---OOOOX--XXXXXX---OXOOX--OOOXOX----OOXX----XXXX-- O', score: 4, moves: ['g2'] },
  { number: 48, position: '-----X--X-XXX---XXXXOO--XOXOOXX-XOOXXX--XOOXX-----OOOX---XXXXXX- O', score: 28, moves: ['f6'] },
  { number: 49, position: '--OX-O----XXOO--OOOOOXX-OOOOOX--OOOXOXX-OOOOXX-----OOX----X-O--- X', score: 16, moves: ['e1'] },
  { number: 50, position: '----X-----XXX----OOOXOOO-OOOXOOO-OXOXOXO-OOXXOOO--OOXO----O--O-- X', score: 10, moves: ['d8'] },
  { number: 51, position: '----O-X------X-----XXXO-OXXXXXOO-XXOOXOOXXOXXXOO--OOOO-O----OO-- O', score: 6, moves: ['e2', 'a3'] },
  { number: 52, position: '---X-------OX--X--XOOXXXXXXOXXXXXXXOOXXXXXXOOOXX--XO---X-------- O', score: 0, moves: ['a3'] },
  { number: 53, position: '----OO-----OOO---XXXXOOO--XXOOXO-XXXXXOO--OOOXOO--X-OX-O-----X-- X', score: -2, moves: ['d8'] },
  { number: 54, position: '--OOO---XXOO----XXXXOOOOXXXXOX--XXXOXX--XXOOO------OOO-----O---- X', score: -2, moves: ['c7'] },
  { number: 55, position: '--------X-X------XXXXOOOOOXOXX--OOOXXXX-OOXXXX--O-OOOX-----OO--- O', score: 0, moves: ['g6', 'b7', 'e2', 'g4'] },
  { number: 56, position: '--XXXXX---XXXX---OOOXX---OOXOX---OXXXXX-OOOOOXO----OXX---------- O', score: 2, moves: ['h5'] },
  { number: 57, position: '-------------------XXOOO--XXXOOO--XXOXOO-OOOXXXO--OXOO-O-OOOOO-- X', score: -10, moves: ['a6'] },
  { number: 58, position: '--XOOO----OOO----OOOXOO--OOOOXO--OXOXXX-OOXXXX----X-XX---------- X', score: 4, moves: ['g1'] },
  { number: 59, position: '-----------------------O--OOOOO---OOOOOXOOOOXXXX--XXOOXX--XX-O-X X', score: 64, moves: ['h4', 'g8', 'e8'] },
];
