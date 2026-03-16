import json
import heapq
from collections import defaultdict

# -------------------------
# CONFIG
# -------------------------

JSON_FILE       = "seeds.json"
BRACKET_FILE    = "bracket.json"
BUDGET          = 67
TOP_TEAMS       = 50
MAX_PER_WEIGHT  = 16
PERSONAL_WEIGHT = 0.35  # multiplicative modifier: best-rated in class gets +35% of seed score
RECORD_WEIGHT   = 0.20  # multiplicative modifier for unrated wrestlers using win percentage
UNKNOWN_PENALTY = 0.0   # flat penalty for wrestlers with neither rating nor record

WEIGHTS = [125, 133, 141, 149, 157, 165, 174, 184, 197, 285]

# -------------------------
# SCORING TABLES
# -------------------------

SEED_POINTS = {
    1: 20,  2: 16,  3: 13,  4: 11,
    5:  9,  6:  7,  7:  6,  8:  5,
    9:  4, 10: 3.5, 11:  3,
    12: 2.5, 13: 2, 14: 1.8,
    15: 1.5, 16: 1.2,
}

SEED_PRICE = {
    1: 16, 2: 12, 3: 10, 4: 9,
    5:  7, 6:  6, 7:  4, 8: 3,
}

# Points awarded for each final placement (used in round-by-round EV rollup)
PLACE_POINTS = {
    1: 20, 2: 16, 3: 13, 4: 11,
    5:  9, 6:  7, 7:  6, 8:  5,
}

# Average points for a 5th-8th place finish (QF loser wrestleback outcome)
AVG_PLACE_5_8 = (PLACE_POINTS[5] + PLACE_POINTS[6] +
                 PLACE_POINTS[7] + PLACE_POINTS[8]) / 4   # 6.75

# Average points for a 3rd-4th place finish (SF loser wrestleback outcome)
AVG_PLACE_3_4 = (PLACE_POINTS[3] + PLACE_POINTS[4]) / 2  # 12.0

# -------------------------
# WIN PROBABILITY MODEL
# Logistic model combining seed gap and wrestler strength.
# seed_a / strength_a = the wrestler we are evaluating
# seed_b / strength_b = their projected opponent
# strength is centered at 1.0; personal/record adjustments push it above 1.0
# -------------------------

def win_prob(seed_a, strength_a, seed_b, strength_b):
    seed_gap  = seed_b - seed_a               # positive = A is better seeded
    str_gap   = (strength_a - strength_b) * 4 # scale to match seed-gap magnitude
    total_gap = seed_gap + str_gap
    return 1 / (1 + 10 ** (-total_gap / 8))

# -------------------------
# SIMPLIFIED AA PROBABILITY FOR SEEDS 9-16
# These wrestlers lose R1 in the champ bracket and must win
# 3-4 wrestleback matches to place. Much harder path.
# -------------------------

WRESTLEBACK_AA = {
    9:  0.28, 10: 0.25, 11: 0.22, 12: 0.20,
    13: 0.18, 14: 0.15, 15: 0.13, 16: 0.11,
}

# -------------------------
# LOAD BRACKET DATA
# -------------------------

with open(BRACKET_FILE) as f:
    brackets = json.load(f)

# bracket_paths[weight][seed] = {"r2": opp_seed, "qf": opp_seed, "sf": opp_seed, "final": opp_seed}
bracket_paths = {}
for weight_str, data in brackets.items():
    weight = int(weight_str)
    bracket_paths[weight] = {
        int(seed): path
        for seed, path in data["projected_path"].items()
    }

# -------------------------
# LOAD & ENRICH DATA
# -------------------------

with open(JSON_FILE) as f:
    wrestlers = json.load(f)

by_weight = defaultdict(list)

for w in wrestlers:
    w["price"] = SEED_PRICE.get(w["seed"], 0)

    # Parse win/loss record → win percentage
    record = w.get("record")
    if record and "-" in str(record):
        try:
            wins, losses = map(int, str(record).split("-"))
            total = wins + losses
            w["win_pct"] = wins / total if total > 0 else None
        except ValueError:
            w["win_pct"] = None
    else:
        w["win_pct"] = None

    by_weight[w["weight"]].append(w)

# -------------------------
# NORMALIZE PERSONAL RATINGS (per weight class)
# 0 = least-favored rated wrestler (no penalty vs unrated)
# 1 = most-favored rated wrestler  (+35% strength boost)
# -------------------------

for weight, group in by_weight.items():
    rated  = [w for w in group if w["personal_rating"] is not None]
    scores = [w["personal_rating"] for w in rated]

    if not scores:
        for w in group:
            w["rating_norm"] = None
        continue

    r_min, r_max = min(scores), max(scores)

    for w in group:
        r = w["personal_rating"]
        if r is None:
            w["rating_norm"] = None
        elif r_max == r_min:
            w["rating_norm"] = 0.0
        else:
            w["rating_norm"] = (r - r_min) / (r_max - r_min)

# -------------------------
# COMPUTE STRENGTH MODIFIER
# 1.0 = baseline. Higher = stronger than seed alone suggests.
# Used in win_prob() to adjust upset likelihood.
# Priority: personal rating > win percentage > seed only
# -------------------------

for group in by_weight.values():
    for w in group:
        if w["rating_norm"] is not None:
            w["strength"]     = 1.0 + PERSONAL_WEIGHT * w["rating_norm"]
            w["score_source"] = "personal"
        elif w["win_pct"] is not None:
            record_norm       = (w["win_pct"] - 0.5) * 2
            w["strength"]     = 1.0 + RECORD_WEIGHT * record_norm
            w["score_source"] = "record"
        else:
            w["strength"]     = 1.0 - UNKNOWN_PENALTY
            w["score_source"] = "seed"

# -------------------------
# BUILD SEED→STRENGTH LOOKUP PER WEIGHT
# win_prob() needs the projected opponent's strength too.
# Falls back to 1.0 for seeds not in seeds.json.
# -------------------------

seed_strength = {}
for weight, group in by_weight.items():
    seed_strength[weight] = {}
    for w in group:
        s = w["seed"]
        if s not in seed_strength[weight] or w["strength"] > seed_strength[weight][s]:
            seed_strength[weight][s] = w["strength"]

# -------------------------
# ROUND-BY-ROUND EXPECTED POINTS
#
# Seeds 1-8 (champ bracket path from bracket.json):
#   Simulate R2 → QF → SF → Final using win_prob().
#   Accumulate expected points across all placement outcomes.
#
#   Placement outcomes:
#     Win all 4    → 1st  (20 pts)
#     Lose final   → 2nd  (16 pts)
#     Lose SF      → 3rd or 4th via wrestleback  (avg 12 pts)
#     Lose QF      → 5th-8th via wrestleback     (avg 6.75 pts)
#     Lose R2      → small AA chance via wrestleback (~15% of avg 6.75)
#
# Seeds 9-16 (wrestleback path):
#   Simpler model: WRESTLEBACK_AA × strength × seed_score
# -------------------------

for weight, group in by_weight.items():
    paths   = bracket_paths.get(weight, {})
    str_lkp = seed_strength.get(weight, {})

    for w in group:
        seed = w["seed"]
        s_a  = w["strength"]

        if seed <= 8 and seed in paths:
            path = paths[seed]

            s_r2    = str_lkp.get(path["r2"],    1.0)
            s_qf    = str_lkp.get(path["qf"],    1.0)
            s_sf    = str_lkp.get(path["sf"],    1.0)
            s_final = str_lkp.get(path["final"], 1.0)

            p_win_r2    = win_prob(seed, s_a, path["r2"],    s_r2)
            p_win_qf    = win_prob(seed, s_a, path["qf"],    s_qf)
            p_win_sf    = win_prob(seed, s_a, path["sf"],    s_sf)
            p_win_final = win_prob(seed, s_a, path["final"], s_final)

            # Cumulative probabilities of reaching each round
            p_reach_qf    = p_win_r2
            p_reach_sf    = p_win_r2 * p_win_qf
            p_reach_final = p_win_r2 * p_win_qf * p_win_sf
            p_champ       = p_win_r2 * p_win_qf * p_win_sf * p_win_final

            # Probability of losing at each stage
            p_lose_final  = p_reach_final * (1 - p_win_final)
            p_lose_sf     = p_reach_sf    * (1 - p_win_sf)
            p_lose_qf     = p_reach_qf    * (1 - p_win_qf)
            p_lose_r2     = 1 - p_win_r2

            exp_pts = (
                p_champ      * PLACE_POINTS[1]    +   # 1st
                p_lose_final * PLACE_POINTS[2]    +   # 2nd
                p_lose_sf    * AVG_PLACE_3_4      +   # 3rd or 4th
                p_lose_qf    * AVG_PLACE_5_8      +   # 5th-8th
                p_lose_r2    * 0.15 * AVG_PLACE_5_8   # rare AA from wrestleback
            )

            w["expected_points"] = exp_pts
            w["p_champ"]         = p_champ
            w["p_aa"]            = p_reach_qf     # reaching QF = AA guaranteed

        else:
            # Seeds 9-16: wrestleback path
            aa_prob              = WRESTLEBACK_AA.get(seed, 0.08)
            base_pts             = SEED_POINTS.get(seed, 1) * s_a
            w["expected_points"] = base_pts * aa_prob
            w["p_champ"]         = 0.0
            w["p_aa"]            = aa_prob

# -------------------------
# PARETO PRUNING
# -------------------------

def pareto_prune(options):
    pruned = []
    for w in options:
        dominated = any(
            o is not w
            and o["price"]           <  w["price"]
            and o["expected_points"] >= w["expected_points"]
            for o in options
        )
        if not dominated:
            pruned.append(w)
    return pruned

for weight in WEIGHTS:
    by_weight[weight] = pareto_prune(by_weight[weight])

# -------------------------
# LIMIT CANDIDATES PER WEIGHT
# -------------------------

for weight in WEIGHTS:
    for w in by_weight[weight]:
        w["value"] = (
            w["expected_points"]
            if w["price"] == 0
            else w["expected_points"] / w["price"]
        )
    by_weight[weight] = sorted(
        by_weight[weight], key=lambda x: x["value"], reverse=True
    )[:MAX_PER_WEIGHT]

    by_weight[weight].sort(key=lambda x: -x["expected_points"])

# -------------------------
# PRECOMPUTE PRUNING BOUNDS
# -------------------------

n = len(WEIGHTS)
max_remaining      = [0.0] * n
min_cost_remaining = [0]   * n

for i in reversed(range(n)):
    group    = by_weight[WEIGHTS[i]]
    best     = max(w["expected_points"] for w in group)
    cheapest = min(w["price"]           for w in group)
    if i == n - 1:
        max_remaining[i]      = best
        min_cost_remaining[i] = cheapest
    else:
        max_remaining[i]      = best     + max_remaining[i + 1]
        min_cost_remaining[i] = cheapest + min_cost_remaining[i + 1]

# -------------------------
# BRANCH-AND-BOUND SEARCH
# -------------------------

top_teams = []
counter   = 0

def search(i, cost, score, team):
    global counter

    if cost > BUDGET:
        return

    if i < n:
        if cost + min_cost_remaining[i] > BUDGET:
            return
        if len(top_teams) >= TOP_TEAMS and score + max_remaining[i] <= top_teams[0][0]:
            return

    if i == n:
        counter += 1
        entry = (score, counter, list(team))
        if len(top_teams) < TOP_TEAMS:
            heapq.heappush(top_teams, entry)
        elif score > top_teams[0][0]:
            heapq.heapreplace(top_teams, entry)
        return

    for w in by_weight[WEIGHTS[i]]:
        team.append(w)
        search(i + 1, cost + w["price"], score + w["expected_points"], team)
        team.pop()

search(0, 0, 0, [])

# -------------------------
# OUTPUT
# -------------------------

print(f"\nTOP {TOP_TEAMS} TEAMS  (budget: {BUDGET})\n")

SOURCE_LABEL = {"personal": "pers", "record": " rec", "seed": "seed"}

for rank, (score, _, team) in enumerate(sorted(top_teams, reverse=True), 1):
    total_cost    = sum(w["price"] for w in team)
    rated_count   = sum(1 for w in team if w["personal_rating"] is not None)
    unrated_count = len(team) - rated_count
    print(
        f"TEAM {rank:2d}  |  Score: {score:.2f}  |  Cost: {total_cost}  "
        f"|  Rated: {rated_count}/10  Unrated: {unrated_count}/10"
    )
    for w in team:
        rating_str = f"{w['personal_rating']:.1f}" if w["personal_rating"] is not None else " -- "
        wpct_str   = f"{w['win_pct']:.0%}"         if w["win_pct"]        is not None else " -- "
        src        = SOURCE_LABEL.get(w["score_source"], "????")
        print(
            f"  {w['weight']:>3}  {w['name']:<28} ({w['school']:<20}) "
            f"Seed: {w['seed']:>2}  Price: {w['price']:>2}  "
            f"Rating: {rating_str}  WPct: {wpct_str}  "
            f"Str: {w['strength']:.2f}  AA%: {w['p_aa']:.0%}  "
            f"Champ%: {w['p_champ']:.0%}  Src: {src}  Proj: {w['expected_points']:.2f}"
        )
    print()