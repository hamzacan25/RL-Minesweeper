#!/usr/bin/env python3
"""Train the teacher-student agent via self-play sessions."""

import argparse

from backend.game import GameSession
from models.teacher_student.agent import TeacherStudentAgent


def run_episode(agent: TeacherStudentAgent, width: int, height: int, num_mines: int, seed: int | None) -> bool:
    game = GameSession(width=width, height=height, num_mines=num_mines, seed=seed)

    while not game.is_game_over():
        state = game.get_state()
        action = agent.act(state)
        game.step(*action)

    reward = 1 if game.is_win() else 0
    agent.observe(
        {
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": game.get_state(),
            "done": True,
        }
    )
    return game.is_win()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TeacherStudentAgent via self-play.")
    parser.add_argument("--episodes", type=int, default=200, help="Number of self-play games to run.")
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--num-mines", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save", type=str, default="models/teacher_student/policy.json")
    args = parser.parse_args()

    agent = TeacherStudentAgent(config={"seed": args.seed})
    wins = 0
    for episode in range(1, args.episodes + 1):
        wins += 1 if run_episode(agent, args.width, args.height, args.num_mines, args.seed) else 0
        if episode % 25 == 0:
            win_rate = wins / episode
            print(f"Episode {episode}: win rate {win_rate:.1%}")

    agent.save(args.save)
    print(f"Saved policy to {args.save}")


if __name__ == "__main__":
    main()
