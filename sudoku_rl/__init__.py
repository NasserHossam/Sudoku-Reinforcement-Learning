from gymnasium.envs.registration import register

register(id="Sudoku-v0", entry_point="sudoku_rl.env:SudokuEnv")
