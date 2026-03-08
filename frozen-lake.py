"""
Policy Learning with a Language Bottleneck (PLLB) — FrozenLake Edition: 
A Q-learning agent solves OpenAI Gym's FrozenLake-v1. Every N episodes
it asks Claude to generate a plain-English rule from its best/worst runs,
then uses that rule to bias future Q-value updates.
"""

import os
import random
import gymnasium as gym
import anthropic
from dataclasses import dataclass, field
from typing import Optional

#Training config
ITERATIONS        = 10
EPISODES_PER_ITER = 40
MAX_STEPS         = 100
TOP_N             = 4       # contrastive examples sent to Claude
ALPHA             = 0.3     # Q-learning rate
GAMMA             = 0.95    # discount factor
LAMBDA            = 0.5     # rule regularisation strength
START_EPSILON     = 0.5     # exploration rate (decays each iteration)

# FrozenLake grid (4x4). S=start F=frozen H=hole G=goal
MAP = [
    "SFFF",
    "FHFH",
    "FFFH",
    "HFFG",
]
GRID_SIZE = 4

# Here we label each action. OpenAIGym uses integers for each action, and we label them for Claude
GYM_ACTIONS   = [0, 1, 2, 3]
ACTION_NAMES  = {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}
ACTION_LOOKUP = {"LEFT": 0, "DOWN": 1, "RIGHT": 2, "UP": 3}

#convert a tile into a (row, column) pair for reasoning purposes
def state_to_rc(state: int):
    return divmod(state, GRID_SIZE)

#convert a row, column pair back into a tile
def rc_to_state(r: int, c: int) -> int:
    return r * GRID_SIZE + c

#identify where the tile is at on the map 
def tile_at(state: int) -> str:
    r, c = state_to_rc(state)
    return MAP[r][c]

#creates a score-sheet for each possible (tile, action)
def make_q() -> dict:
    return {s: {a: 0.0 for a in GYM_ACTIONS}
            for s in range(GRID_SIZE * GRID_SIZE)}

#translating claude words into a small bonus per action to nudge the agent
def rule_boost(rule: str, state: int) -> dict:
    boost = {a: 0.0 for a in GYM_ACTIONS}
    if not rule:
        return boost

    rl = rule.lower()
    r, c = state_to_rc(state)

    # Direction keywords
    if "right" in rl:  boost[2] += 1.5   # RIGHT
    if "down"  in rl:  boost[1] += 1.5   # DOWN
    if "left"  in rl:  boost[0] += 0.5   # LEFT
    if "up"    in rl:  boost[3] += 0.5   # UP

    # Goal is bottom-right which is always a useful nudge based on this map
    if any(w in rl for w in ("goal", "bottom-right", "bottom right", "southeast")):
        boost[2] += 1.0   # RIGHT
        boost[1] += 1.0   # DOWN

    # Hole avoidance: boost away from known hole positions
    # Holes at (1,1), (1,3), (2,3), (3,0) in 4x4 default map
    if "hole" in rl or "avoid" in rl or "fall" in rl:
        hole_states = {rc_to_state(1,1), rc_to_state(1,3),
                       rc_to_state(2,3), rc_to_state(3,0)}
        # If stepping right or down would land on a hole, penalise it
        right_state = rc_to_state(r, min(c + 1, GRID_SIZE - 1))
        down_state  = rc_to_state(min(r + 1, GRID_SIZE - 1), c)
        if right_state in hole_states: boost[2] -= 2.0
        if down_state  in hole_states: boost[1] -= 2.0
    return boost


#Begin episode runner 
@dataclass
class Episode:
    steps:    list  = field(default_factory=list)   # list of (state, action_name, tile)
    reward:   float = 0.0
    success:  bool  = False

def run_episode(env, q: dict, rule: Optional[str], epsilon: float) -> Episode:
    state, _ = env.reset()
    ep = Episode(steps=[(state, None, tile_at(state))])

    for _ in range(MAX_STEPS):
        # epsilon-greedy with optional rule boost
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            boosted = {a: q[state][a] + LAMBDA * rule_boost(rule, state)[a]
                       for a in GYM_ACTIONS}
            action = max(boosted, key=boosted.get)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Q-update using standard Bellman
        max_next = max(q[next_state].values())
        q[state][action] += ALPHA * (reward + GAMMA * max_next - q[state][action])
        ep.reward += reward
        ep.steps.append((next_state, ACTION_NAMES[action], tile_at(next_state)))
        state = next_state

        if done:
            ep.success = (reward == 1.0)
            break
    return ep


#ask Claude for a strategy rule 
def format_episodes(episodes: list[Episode]) -> str:
    lines = []
    for i, ep in enumerate(episodes, 1):
        # Show first 8 steps so the prompt stays concise
        path = " → ".join(
            f"{ACTION_NAMES.get(a, 'START')}→{tile}(state {s})"
            if a else f"START(state {s})"
            for s, a, tile in ep.steps[:8]
        )
        if len(ep.steps) > 8:
            path += " → ..."
        lines.append(f"  [{i}] {path}")
        lines.append(f"       total_reward={ep.reward:.1f}  reached_goal={ep.success}")
    return "\n".join(lines)

def gen_rule(client: anthropic.Anthropic,
             high_eps: list[Episode],
             low_eps:  list[Episode]) -> str:
    prompt = f"""You are analysing an AI agent learning to navigate FrozenLake.
It is a 4x4 grid. The agent starts top-left (state 0) and must reach the goal bottom-right (state 15).
Tiles: S=start, F=frozen (safe), H=hole (fall in, episode over, reward 0), G=goal (reward 1).
Actions: LEFT, DOWN, RIGHT, UP. The ice is slippery — the agent may slide sideways.
Holes are at states 5, 7, 11, 12.

HIGH REWARD episodes (reached goal or came close):
{format_episodes(high_eps)}

LOW REWARD episodes (fell in holes or got stuck):
{format_episodes(low_eps)}

Based on the contrast between these episodes, output a single concise rule (1-2 sentences)
the agent should follow to reach the goal. Start with "I should". No other text."""

    msg = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=120,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip().split("\n")[0].strip()

#Functions to display what's going on

BLUE  = "\033[94m"
RED   = "\033[91m"
GREEN = "\033[92m"
CYAN  = "\033[96m"
BOLD  = "\033[1m"
DIM   = "\033[2m"
RESET = "\033[0m"

ACTION_ARROWS = {0: "←", 1: "↓", 2: "→", 3: "↑"}

def print_header():
    print(f"\n{BOLD}{'─'*62}")
    print("  PLLB Implementation on Frozen-Lake env using Claude")
    print(f"{'─'*62}{RESET}\n")
    print("  Map layout:")
    for row in MAP:
        pretty = row.replace("H", f"{RED}H{RESET}").replace("G", f"{GREEN}G{RESET}").replace("S", f"{CYAN}S{RESET}")
        print(f"    {pretty}")
    print()

def print_grid(q: dict):
    #Print 4x4 grid showing best action arrow per cell.
    print(f"\n  {BOLD}Best action per cell:{RESET}")
    print("  ┌───┬───┬───┬───┐")
    for r in range(GRID_SIZE):
        row_str = "  │"
        for c in range(GRID_SIZE):
            s = rc_to_state(r, c)
            tile = MAP[r][c]
            if tile == "H":
                row_str += f" {RED}X{RESET} │"
            elif tile == "G":
                row_str += f" {GREEN}G{RESET} │"
            else:
                best = max(q[s], key=q[s].get)
                arrow = ACTION_ARROWS[best]
                row_str += f" {arrow} │"
        print(row_str)
        if r < GRID_SIZE - 1:
            print("  ├───┼───┼───┼───┤")
    print("  └───┴───┴───┴───┘")
    print(f"  {RED}X{RESET}=hole  {GREEN}G{RESET}=goal  arrows=best action\n")

def print_stats(episodes: list[Episode]):
    rewards   = [ep.reward  for ep in episodes]
    successes = [ep.success for ep in episodes]
    avg  = sum(rewards)   / len(rewards)
    rate = sum(successes) / len(successes) * 100
    color = GREEN if rate > 0 else RED
    print(f"  Avg reward: {color}{avg:.3f}{RESET}  |  "
          f"Success rate: {color}{rate:.0f}%{RESET}  |  "
          f"Episodes: {len(episodes)}")

def print_rule(rule: str, iteration: int):
    print(f"\n  {BOLD}Rule from Claude (iter {iteration}):{RESET}")
    print(f"  {CYAN}❝ {rule} ❞{RESET}\n")


#main training loop 
def train():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(f"{RED}Error: ANTHROPIC_API_KEY not set.{RESET}")
        print("  export ANTHROPIC_API_KEY='sk-ant-...'")
        return

    client = anthropic.Anthropic(api_key=api_key)

    # is_slippery=True matches the paper's intent (stochastic env)
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)

    q    = make_q()
    rule = None
    rule_history = []

    print_header()
    print_grid(q)

    for iteration in range(1, ITERATIONS + 1):
        epsilon = max(0.05, START_EPSILON - (iteration - 1) * 0.1)
        print(f"{BOLD}── Iteration {iteration}/{ITERATIONS}  "
              f"(ε={epsilon:.2f}, λ={LAMBDA}) ──{RESET}")
        print(f"  Collecting {EPISODES_PER_ITER} episodes", end="", flush=True)

        episodes = []
        for i in range(EPISODES_PER_ITER):
            ep = run_episode(env, q, rule, epsilon)
            episodes.append(ep)
            if (i + 1) % 8 == 0:
                print(".", end="", flush=True)
        print()

        print_stats(episodes)

        # Contrastive selection: top N and bottom N by reward
        sorted_eps = sorted(episodes, key=lambda e: e.reward, reverse=True)
        high_eps   = sorted_eps[:TOP_N]
        low_eps    = sorted_eps[-TOP_N:]

        print(f"\n  {CYAN}Calling Claude for a rule…{RESET}", end="", flush=True)
        try:
            rule = gen_rule(client, high_eps, low_eps)
        except Exception as e:
            fallback = "I should move right and down toward the goal while avoiding holes."
            print(f"\n  {RED}Claude call failed ({e}) — using fallback rule{RESET}")
            rule = rule or fallback

        print(f"\r  {GREEN}✓ Rule received{RESET}               ")
        print_rule(rule, iteration)

        success_rate = sum(ep.success for ep in episodes) / len(episodes) * 100
        avg_reward   = sum(ep.reward  for ep in episodes) / len(episodes)
        rule_history.append((iteration, rule, avg_reward, success_rate))

        print_grid(q)

    env.close()

    #Final Summary
    print(f"\n{BOLD}{'─'*62}")
    print("  Training complete — Rule evolution across iterations")
    print(f"{'─'*62}{RESET}\n")
    for it, r, avg, sr in rule_history:
        color = GREEN if sr > 0 else RED
        print(f"  Iter {it}  {color}avg_reward={avg:.3f}  success={sr:.0f}%{RESET}")
        print(f"    {CYAN}{r}{RESET}\n")


if __name__ == "__main__":
    train()