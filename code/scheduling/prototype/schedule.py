"""Time grids, candidate teacher paths and forward-pass cost (Chapter 3, "Baseline Sampler and Cost").

Shared by the frozen backbone (where the teacher stops, where the student restarts), the router (cost reported with
each decision) and the calibrator (the candidate paths it chooses from). Plain Python, no dependencies.

    Teacher time grid        t_i = 1 - cos(pi/2 * i/N),  N = 16 released, N = 8 router       (Eq. teacher time grid)
    Candidate teacher paths  k in K = {2, 4, 6},  commit point t_k on the 8-interval grid      (Eq. candidate paths)
    Student schedule         tau_j in {0, 0.0761, 0.2929, 0.6173};  the draft is tau_0,
                             path k restarts from j = k/2, the released system from j = 1
    Cost identity            C = 2e + u + n_s;  router C(k) = 2(k+1) + 1 + (4 - k/2) = 10, 13, 16  (Prop. cost identity)
"""
import math


def sway_grid(intervals):
    """Sway schedule of F5-TTS (coefficient -1): t_i = 1 - cos(pi/2 * i/N), i = 0..N."""
    return [1.0 - math.cos(math.pi / 2.0 * i / intervals) for i in range(intervals + 1)]


# ---------------------------------------------------------------------------- teacher
ROUTER_GRID = sway_grid(8)           # the router's coarser grid, steps twice as large as the released grid
RELEASED_GRID = sway_grid(16)        # the released DMOSpeech 2 grid
RELEASED_STEPS = 8                   # released stop: first point above s = 0.25 on the 16-interval grid (t_8 = 0.2929)
CANDIDATE_PATHS = (2, 4, 6)          # K: only these 8-grid points coincide with a student schedule point
DEFAULT_PATH = 4                     # path of the feasibility pilot and the CPU demo; t_4 = t_8 of the released grid
CFG_PASSES = 2                       # one guided evaluation = conditional + unconditional pass
CFG_STRENGTH = 2.0                   # gamma, the released guidance strength

# ---------------------------------------------------------------------------- student
STUDENT_SCHEDULE = [0.0] + [1.0 - math.cos(math.pi / 2.0 * s) for s in (0.25, 0.50, 0.75)]   # tau_0 .. tau_3
DRAFT_TAU = STUDENT_SCHEDULE[0]      # s_0 is the student step from pure noise
RELEASED_START = 1                   # released code: j = 1, three student steps

# ---------------------------------------------------------------------------- reference costs
RELEASED_PASSES = CFG_PASSES * (RELEASED_STEPS + 1) + (len(STUDENT_SCHEDULE) - RELEASED_START)   # 2*9 + 3 = 21
PAPER_PASSES = 30                    # paper configuration: 14 teacher steps (28 passes) + 2 student steps


def check_path(k):
    if k not in CANDIDATE_PATHS:
        raise ValueError(f"Teacher path k={k!r} is not a candidate path; choose one of {CANDIDATE_PATHS}")
    return int(k)


def commit_time(k):
    """t_k on the 8-interval grid, where the teacher hands over (0.0761, 0.2929, 0.6173)."""
    return ROUTER_GRID[check_path(k)]


def student_start(k):
    """Start index j = k/2 of the student schedule; tau_j equals the commit time t_k."""
    return check_path(k) // 2


def finishing_taus(k):
    """Noise levels of the student's finishing steps after path k: tau_{k/2} .. tau_3 (4 - k/2 steps)."""
    return STUDENT_SCHEDULE[student_start(k):]


RELEASED_TAUS = STUDENT_SCHEDULE[RELEASED_START:]


def cost(guided_evaluations, draft, student_steps):
    """Cost identity C = 2e + u + n_s, in forward passes."""
    return CFG_PASSES * int(guided_evaluations) + int(draft) + int(student_steps)


def path_cost(k):
    """Forward passes of the router on path k, whichever payload it selects: (3/2)k + 7."""
    k = check_path(k)
    return {"teacher": CFG_PASSES * (k + 1), "draft": 1, "student": len(finishing_taus(k)),
            "total": cost(k + 1, 1, len(finishing_taus(k)))}
