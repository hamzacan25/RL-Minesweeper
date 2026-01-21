# models/teacher_student/agent.py

import json
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from models.base_agent import BaseAgent

Action = Tuple[str, int, int]


class HeuristicTeacher:
    """
    Teacher policy using simple Minesweeper heuristics:
    - If a revealed number has all mines flagged, reveal remaining neighbors.
    - If a revealed number's hidden neighbors count equals remaining mines, flag them.
    """

    def __init__(self, rng: random.Random):
        self.rng = rng

    def suggest(self, board: List[List[object]]) -> Optional[Action]:
        candidates: List[Action] = []
        height = len(board)
        width = len(board[0]) if height else 0

        for r in range(height):
            for c in range(width):
                value = board[r][c]
                if not isinstance(value, int):
                    continue

                neighbors = self._neighbors(r, c, height, width)
                hidden = [(nr, nc) for nr, nc in neighbors if board[nr][nc] is None]
                if not hidden:
                    continue

                flagged = sum(1 for nr, nc in neighbors if board[nr][nc] == "F")

                if flagged == value:
                    for nr, nc in hidden:
                        candidates.append(("reveal", nr, nc))
                else:
                    remaining = value - flagged
                    if remaining == len(hidden):
                        for nr, nc in hidden:
                            candidates.append(("flag", nr, nc))

        if not candidates:
            return None

        return self.rng.choice(candidates)

    @staticmethod
    def _neighbors(row: int, col: int, height: int, width: int) -> List[Tuple[int, int]]:
        coords = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < height and 0 <= nc < width:
                    coords.append((nr, nc))
        return coords


class StudentPolicy:
    """
    Lightweight imitation learner that tracks teacher preferences
    based on local neighborhood features.
    """

    def __init__(self):
        self.action_counts: Dict[Tuple[int, int, int, int], Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

    def update(self, board: List[List[object]], action: Action) -> None:
        action_type, row, col = action
        feature = self._cell_features(board, row, col)
        self.action_counts[feature][action_type] += 1

    def choose(self, board: List[List[object]], rng: random.Random) -> Action:
        candidates = self._candidate_cells(board)
        if not candidates:
            return ("reveal", 0, 0)

        best_score = -1
        best_action: Optional[Action] = None
        for row, col in candidates:
            feature = self._cell_features(board, row, col)
            reveal_score = self.action_counts[feature].get("reveal", 0)
            flag_score = self.action_counts[feature].get("flag", 0)
            if reveal_score >= flag_score:
                score = reveal_score
                action_type = "reveal"
            else:
                score = flag_score
                action_type = "flag"

            if score > best_score:
                best_score = score
                best_action = (action_type, row, col)

        if best_action and best_score > 0:
            return best_action

        row, col = rng.choice(candidates)
        return ("reveal", row, col)

    def save(self, path: str) -> None:
        payload = {
            "action_counts": [
                {
                    "feature": list(feature),
                    "counts": counts,
                }
                for feature, counts in self.action_counts.items()
            ]
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        self.action_counts.clear()
        for entry in payload.get("action_counts", []):
            feature = tuple(entry["feature"])
            counts = entry.get("counts", {})
            for action, count in counts.items():
                self.action_counts[feature][action] = int(count)

    @staticmethod
    def _candidate_cells(board: List[List[object]]) -> List[Tuple[int, int]]:
        candidates = []
        for r, row in enumerate(board):
            for c, cell in enumerate(row):
                if cell is None:
                    candidates.append((r, c))
        return candidates

    @staticmethod
    def _cell_features(board: List[List[object]], row: int, col: int) -> Tuple[int, int, int, int]:
        height = len(board)
        width = len(board[0]) if height else 0
        revealed_numbers = 0
        number_sum = 0
        flags = 0
        hidden = 0

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < height and 0 <= nc < width:
                    neighbor = board[nr][nc]
                    if neighbor is None:
                        hidden += 1
                    elif neighbor == "F":
                        flags += 1
                    elif isinstance(neighbor, int):
                        revealed_numbers += 1
                        number_sum += neighbor
        return (revealed_numbers, number_sum, flags, hidden)


class TeacherStudentAgent(BaseAgent):
    """
    Agent that alternates between a heuristic teacher and a student policy.
    The student updates its preference model whenever the teacher provides
    a confident action. When the teacher has no suggestion, the student
    chooses based on learned preferences.
    """

    def __init__(self, config: Dict = None):
        super().__init__(config)
        seed = self.config.get("seed")
        self.rng = random.Random(seed)
        self.teacher = HeuristicTeacher(self.rng)
        self.student = StudentPolicy()

    def act(self, observation: Dict) -> Action:
        board = observation["board"]
        suggestion = self.teacher.suggest(board)
        if suggestion is not None:
            self.student.update(board, suggestion)
            return suggestion

        return self.student.choose(board, self.rng)

    def observe(self, transition: Dict[str, object]):
        if transition.get("done") and transition.get("reward", 0) > 0:
            action = transition.get("action")
            state = transition.get("state")
            if action and state:
                self.student.update(state["board"], action)

    def save(self, path: str):
        self.student.save(path)

    def load(self, path: str):
        self.student.load(path)
