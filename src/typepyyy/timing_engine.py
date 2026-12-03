"""
Project Typepyyy - Timing Engine

Generates micro-level keystroke timing (inter-key intervals, dwell times,
rollover overlap, and Shift chord lead/lag) for a stream of key actions.

The engine is *stateful*: it models a two-timescale latent speed process
(fast keystroke momentum + slow arousal/flow waves) so consecutive keystrokes
are correlated rather than independent. It does not own a clock - it reports
intervals, and the caller (pipeline.py) accumulates them into absolute
timestamps. This keeps a single source of truth for time.

Timing model, per keystroke i:

    log(iki_i) = log(effective_base_i) + (a_i - 0.5 * var_a) + (e_i - mu_e)

    a_i = a_fast_i + a_slow_i              (two-timescale AR(1), effective lag-1
                                            persistence phi, stationary var_a)
    e_i ~ centred Gumbel(0, profile.sigma_e)  (right-skewed motor noise, per
                                               Migdal & Rosenberger 2019)

Working in log space keeps intervals positive without clamping, makes the
lag-1 autocorrelation analytically tractable, and allows exact mean-drift
compensation (-0.5 * var_a and -mu_e) so typing speed stays invariant to
target_autocorrelation and noise scale.

Dwell times are decoupled from WPM scaling (per Dhakal et al., CHI 2018) and
sampled from a shifted Gamma distribution matched to each profile's
(dwell_mean_ms, dwell_std_ms) above dwell_floor_ms, modulated by key-class
biomechanics, weak dwell AR(1), and mild pace coupling.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Optional, Union

import numpy as np

# --- Configuration Constants (Research Baselines) ---

# Salthouse (1986) digraph baselines, in ms.
BASE_DELAY_ALTERNATE_HAND = 136.0
BASE_DELAY_SAME_HAND_DIFF_FINGER = 168.0
BASE_DELAY_SAME_FINGER = 218.0

# Space bar is struck with a thumb and overlaps well with either hand.
BASE_DELAY_SPACE = 120.0

# Dhakal et al. CHI 2018 population dwell anchors (average profile).
DWELL_MEAN = 116.0
DWELL_STD = 20.0
DWELL_FLOOR = 40.0

# Target mean typing speed for profile="average", Dhakal et al. CHI 2018.
TARGET_WPM_AVERAGE = 52.0

# Multiplicative noise on the inter-key interval, in log space.
# SIGMA_E is the default Gumbel scale (average profile); SIGMA_A is solved
# from target_autocorrelation in __init__ / calibrate().
SIGMA_E = 0.22
AR1_PHI = 0.90
DEFAULT_TARGET_AUTOCORRELATION = 0.35

# Fallback variance and lag-1 autocorrelation of log(effective_base) over
# ordinary English prose. calibrate() replaces these with values measured on
# the text actually being typed once at least MIN_CALIBRATION_DIGRAPHS digraphs
# are observed.
VAR_LOG_BASE_TYPICAL = 0.0648
RHO_LOG_BASE_TYPICAL = 0.0279
MIN_CALIBRATION_DIGRAPHS = 30

# Physical bounds on a single motor inter-key interval, ms. MIN_IKI_MS reflects
# physical key travel; MAX_MOTOR_IKI_MS bounds extreme parameter combinations
# (e.g. target_autocorrelation very close to phi or high fatigue) so motor
# intervals stay finite and never explode into multi-hour silences or overflow.
MIN_IKI_MS = 15.0
MAX_MOTOR_IKI_MS = 60_000.0
_MAX_LOG_IKI = 20.0

# Bigram and trigram speedup tables.
# SPEED_BOOST_BIGRAM and COMMON_BIGRAMS are preserved for backwards
# compatibility; _effective_base uses graded tiers scaled by each profile's
# bigram_boost_scale.
SPEED_BOOST_BIGRAM = 0.4
COMMON_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
}

BIGRAM_TIER_1 = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es",
})
BIGRAM_TIER_2 = frozenset(COMMON_BIGRAMS) - BIGRAM_TIER_1
BIGRAM_TIER_3 = frozenset({
    "ve", "co", "me", "hi", "ri", "ro", "ic", "ne", "ea", "ra", "li",
    "ch", "ll", "be", "ma", "si", "om", "ur", "ca", "el", "ta", "la", "ns",
    "di", "fo", "ho", "pe", "pr", "no", "ct", "us", "ac", "ot", "il", "tr",
    "ly", "nc", "et", "ut", "ss", "so", "rs", "un",
})

COMMON_TRIGRAMS = frozenset({
    "the", "and", "ing", "her", "hat", "his", "tha", "ere", "for", "ent",
    "ion", "ter", "was", "you", "ith", "ver", "all", "wit", "thi", "tio",
    "est", "ers", "ati", "ate", "res", "ont", "pro", "com", "men", "ess",
    "out", "but", "not", "are", "our", "one", "hav", "ave", "ove", "igh",
    "ght", "str", "con", "per",
})

_BIGRAM_BOOST_TIER_1 = 0.34
_BIGRAM_BOOST_TIER_2 = 0.24
_BIGRAM_BOOST_TIER_3 = 0.12
_TRIGRAM_BOOST = 0.08

# --- Skill Profiles ----------------------------------------------------------

PROFILE_NAMES: tuple[str, ...] = ("novice", "slow", "average", "fast", "expert")
PROFILE_ORDER = PROFILE_NAMES


@dataclass(frozen=True, slots=True)
class TypingProfile:
    """Biomechanical and behavioral parameters for a typing skill tier."""

    name: str
    label: str
    description: str
    target_wpm: float
    iki_multiplier: float
    dwell_mean_ms: float
    dwell_std_ms: float
    dwell_floor_ms: float
    sigma_e: float
    rollover_prob: float
    rollover_overlap_range: tuple[float, float]
    bigram_boost_scale: float
    shift_penalty: float
    shift_lead_range_ms: tuple[float, float]
    shift_lag_range_ms: tuple[float, float]
    row_reach_scale: float
    backspace_burst_factor: float
    min_same_finger_flight_ms: float
    hand_alt_factor: float
    p_burst_range: tuple[int, int]
    spillover_prob: float


PROFILES: dict[str, TypingProfile] = {
    "novice": TypingProfile(
        name="novice",
        label="Novice (~26 WPM)",
        description=(
            "Beginner or hunt-and-peck typist (~26 WPM): slow visual search, "
            "rare rollover, larger reach penalties."
        ),
        target_wpm=26.0,
        iki_multiplier=2.0,
        dwell_mean_ms=128.0,
        dwell_std_ms=28.0,
        dwell_floor_ms=40.0,
        sigma_e=0.30,
        rollover_prob=0.05,
        rollover_overlap_range=(5.0, 18.0),
        bigram_boost_scale=0.40,
        shift_penalty=1.34,
        shift_lead_range_ms=(85.0, 180.0),
        shift_lag_range_ms=(45.0, 110.0),
        row_reach_scale=1.50,
        backspace_burst_factor=0.55,
        min_same_finger_flight_ms=55.0,
        hand_alt_factor=1.06,
        p_burst_range=(4, 7),
        spillover_prob=0.22,
    ),
    "slow": TypingProfile(
        name="slow",
        label="Slow (~35 WPM)",
        description=(
            "Careful, unhurried typist (~35 WPM): steady cadence, light "
            "rollover, moderate reach overhead."
        ),
        target_wpm=35.0,
        iki_multiplier=1.5,
        dwell_mean_ms=122.0,
        dwell_std_ms=23.0,
        dwell_floor_ms=40.0,
        sigma_e=0.26,
        rollover_prob=0.15,
        rollover_overlap_range=(5.0, 24.0),
        bigram_boost_scale=0.70,
        shift_penalty=1.25,
        shift_lead_range_ms=(55.0, 125.0),
        shift_lag_range_ms=(30.0, 75.0),
        row_reach_scale=1.25,
        backspace_burst_factor=0.42,
        min_same_finger_flight_ms=40.0,
        hand_alt_factor=1.00,
        p_burst_range=(6, 10),
        spillover_prob=0.30,
    ),
    "average": TypingProfile(
        name="average",
        label="Average (~52 WPM)",
        description=(
            "Everyday adult typist (~52 WPM): balanced motor rhythm, ~116 ms "
            "dwells, moderate cross-hand rollover."
        ),
        target_wpm=52.0,
        iki_multiplier=1.0,
        dwell_mean_ms=116.0,
        dwell_std_ms=20.0,
        dwell_floor_ms=40.0,
        sigma_e=0.22,
        rollover_prob=0.30,
        rollover_overlap_range=(5.0, 30.0),
        bigram_boost_scale=1.00,
        shift_penalty=1.18,
        shift_lead_range_ms=(35.0, 85.0),
        shift_lag_range_ms=(18.0, 52.0),
        row_reach_scale=1.00,
        backspace_burst_factor=0.34,
        min_same_finger_flight_ms=28.0,
        hand_alt_factor=0.98,
        p_burst_range=(8, 13),
        spillover_prob=0.40,
    ),
    "fast": TypingProfile(
        name="fast",
        label="Fast (~74 WPM)",
        description=(
            "Proficient touch typist (~74 WPM): tight rhythm, clear hand "
            "alternation advantage, frequent rollover."
        ),
        target_wpm=74.0,
        iki_multiplier=0.7,
        dwell_mean_ms=106.0,
        dwell_std_ms=17.0,
        dwell_floor_ms=40.0,
        sigma_e=0.19,
        rollover_prob=0.50,
        rollover_overlap_range=(8.0, 42.0),
        bigram_boost_scale=1.15,
        shift_penalty=1.12,
        shift_lead_range_ms=(25.0, 62.0),
        shift_lag_range_ms=(14.0, 40.0),
        row_reach_scale=0.85,
        backspace_burst_factor=0.29,
        min_same_finger_flight_ms=20.0,
        hand_alt_factor=0.94,
        p_burst_range=(10, 16),
        spillover_prob=0.50,
    ),
    "expert": TypingProfile(
        name="expert",
        label="Expert (~100 WPM)",
        description=(
            "High-speed touch typist (~100 WPM): high rollover overlap, "
            "minimal reach penalty, rapid correction bursts."
        ),
        target_wpm=100.0,
        iki_multiplier=0.52,
        dwell_mean_ms=96.0,
        dwell_std_ms=15.0,
        dwell_floor_ms=40.0,
        sigma_e=0.16,
        rollover_prob=0.66,
        rollover_overlap_range=(12.0, 56.0),
        bigram_boost_scale=1.25,
        shift_penalty=1.08,
        shift_lead_range_ms=(18.0, 46.0),
        shift_lag_range_ms=(10.0, 32.0),
        row_reach_scale=0.70,
        backspace_burst_factor=0.26,
        min_same_finger_flight_ms=15.0,
        hand_alt_factor=0.90,
        p_burst_range=(12, 19),
        spillover_prob=0.58,
    ),
}

# Derived from PROFILES; preserves slow=1.5, average=1.0, fast=0.7.
PROFILE_MULTIPLIERS: dict[str, float] = {
    name: PROFILES[name].iki_multiplier for name in PROFILE_NAMES
}


def get_profile(name: str) -> TypingProfile:
    """Return the TypingProfile for `name`, or raise ValueError if unknown."""
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError(
            f"unknown profile {name!r}; expected one of {list(PROFILE_NAMES)}"
        )
    return PROFILES[name]


# Global scale factor applied to every inter-key interval so that
# profile="average" lands near TARGET_WPM_AVERAGE on ordinary English prose.
# Derived empirically with the default within-document dynamics enabled.
# See tests/test_timing_engine.py::test_average_profile_types_at_the_target_rate.
WPM_CALIBRATION = 1.735

# Minor per-profile prose-baseline normalization compensating for the net
# mean shift from profile-specific bigram_boost_scale, row_reach_scale,
# hand_alt_factor, and shift_penalty so each tier hits its target_wpm on
# English prose while preserving all relative biomechanical contrasts.
_PROFILE_WPM_NORM: dict[str, float] = {
    "novice": 0.895,
    "slow": 0.945,
    "average": 1.000,
    "fast": 1.045,
    "expert": 1.055,
}

# Default rollover constants (average profile anchors).
ROLLOVER_PROBABILITY = 0.30
ROLLOVER_REACH_MS = 40.0
ROLLOVER_OVERLAP_RANGE = (5.0, 30.0)

# --- Within-document dynamics --------------------------------------------------

# Fatigue: motor intervals inflate by this fraction per ten minutes of active
# typing (typing time, not pauses or session gaps; the pipeline owns those).
# 0.03 is a 3% slowdown over ten minutes; 0 disables the drift.
FATIGUE_RATE = 0.03
MAX_FATIGUE_RATE = 10.0
MAX_WITHIN_DOC_MULTIPLIER = 100.0

# Warmup: the first keystrokes of a session run this fraction slow, decaying
# exponentially with time constant WARMUP_TAU_MS, so the effect is mostly gone
# within the first minute. 0 disables it.
WARMUP_STRENGTH = 0.10
WARMUP_TAU_MS = 25_000.0

# Familiarity: a digraph already typed in this document runs faster on
# repetition, approaching this fraction asymptotically. The cache is
# document-level, so it persists across session gaps. 0 disables it.
FAMILIARITY_BOOST = 0.08

# --- Keyboard geometry -------------------------------------------------------

# 'b' belongs to the left index finger, and Tab sits on the left pinky column.
LEFT_HAND_KEYS = set("qwertasdfgbzxcv12345`~!@#$%\t")
RIGHT_HAND_KEYS = set("yuiophjklnm67890-=[]\\;',./^&*()_+{}|:\"<>?")

# Finger numbering: 1-4 left (1 = pinky, 2 = ring, 3 = middle, 4 = index),
# 7-10 right (7 = index, 8 = middle, 9 = ring, 10 = pinky), 11 = thumb.
# Both index columns share a single finger ID per hand so cross-column
# index-finger digraphs (e.g. 'rt', 'tr', 'un', 'nu', 'fb') are classified as
# same-finger rather than different-finger.
FINGER_MAP = {
    'q': 1, 'a': 1, 'z': 1, '1': 1, '`': 1, '\t': 1,
    'w': 2, 's': 2, 'x': 2, '2': 2,
    'e': 3, 'd': 3, 'c': 3, '3': 3,
    'r': 4, 'f': 4, 'v': 4, '4': 4,
    't': 4, 'g': 4, 'b': 4, '5': 4,
    'y': 7, 'h': 7, 'n': 7, '6': 7,
    'u': 7, 'j': 7, 'm': 7, '7': 7,
    'i': 8, 'k': 8, ',': 8, '8': 8,
    'o': 9, 'l': 9, '.': 9, '9': 9,
    'p': 10, ';': 10, '/': 10, '0': 10, '-': 10, '=': 10,
    '[': 10, ']': 10, '\\': 10, "'": 10,
    ' ': 11,
}

# Characters that require Shift, mapped to the unshifted key in the same
# position. Typing these costs an extra pinky press on the opposite hand.
SHIFTED_CHARS = {
    '!': '1', '@': '2', '#': '3', '$': '4', '%': '5',
    '^': '6', '&': '7', '*': '8', '(': '9', ')': '0',
    '_': '-', '+': '=', '{': '[', '}': ']', '|': '\\',
    ':': ';', '"': "'", '<': ',', '>': '.', '?': '/', '~': '`',
}

# Cost of acquiring Shift, as a multiplier on the inter-key interval (average).
SHIFT_PENALTY = 1.18
_SHIFT_HOLD_FACTOR = 1.04
_SHIFT_RELEASE_FACTOR = 1.05

# Tab is left-pinky; Enter and Backspace are right-pinky reaches.
TAB_FINGER = 1
ENTER_FINGER = 10
BACKSPACE_FINGER = 10

# Backspace is represented in the keystroke stream by this character.
BACKSPACE = "\b"

# Physical QWERTY (row, col) coordinates for base keys.
# Row 0 = number row, 1 = top alpha, 2 = home row, 3 = bottom alpha, 4 = space.
KEY_POSITIONS: dict[str, tuple[int, int]] = {
    '`': (0, 0), '1': (0, 1), '2': (0, 2), '3': (0, 3), '4': (0, 4),
    '5': (0, 5), '6': (0, 6), '7': (0, 7), '8': (0, 8), '9': (0, 9),
    '0': (0, 10), '-': (0, 11), '=': (0, 12), BACKSPACE: (0, 13),
    '\t': (1, 0), 'q': (1, 1), 'w': (1, 2), 'e': (1, 3), 'r': (1, 4),
    't': (1, 5), 'y': (1, 6), 'u': (1, 7), 'i': (1, 8), 'o': (1, 9),
    'p': (1, 10), '[': (1, 11), ']': (1, 12), '\\': (1, 13),
    'a': (2, 1), 's': (2, 2), 'd': (2, 3), 'f': (2, 4), 'g': (2, 5),
    'h': (2, 6), 'j': (2, 7), 'k': (2, 8), 'l': (2, 9), ';': (2, 10),
    "'": (2, 11), '\n': (2, 12), '\r': (2, 12),
    'z': (3, 1), 'x': (3, 2), 'c': (3, 3), 'v': (3, 4), 'b': (3, 5),
    'n': (3, 6), 'm': (3, 7), ',': (3, 8), '.': (3, 9), '/': (3, 10),
    ' ': (4, 5),
}

# Biomechanical multipliers applied inside _effective_base.
_SAME_KEY_REPEAT_FACTOR = 0.76
_INWARD_ROLL_FACTOR = 0.94
_OUTWARD_ROLL_FACTOR = 1.06
_WORD_TO_SPACE_FACTOR = 0.94
_SPACE_TO_WORD_FACTOR = 1.28
_DOUBLE_SPACE_FACTOR = 0.90

# Key-class dwell multipliers, centered near 1.0 across ordinary English prose.
_DWELL_CLASS_MULTIPLIERS: dict[str, float] = {
    "home_row": 0.96,
    "top_bottom": 1.02,
    "pinky": 1.08,
    "number_sym": 1.10,
    "space": 1.07,
    "backspace": 1.06,
    "enter": 1.15,
}
_HOME_ROW_CENTER_KEYS = frozenset("sdfghjkl")
_PINKY_FINGERS = frozenset({1, 10})
_RING_FINGERS = frozenset({2, 9})

# Dwell AR(1) and pace-coupling parameters.
_DWELL_AR_PHI = 0.55
_DWELL_AR_SIGMA = 0.11
_DWELL_PACE_COUPLING = 0.30

# Backspace burst and auto-repeat timing parameters.
_BACKSPACE_BURST_DWELL_FACTOR = 0.68
_BACKSPACE_AUTOREPEAT_MIN_RUN = 7
_BACKSPACE_AUTOREPEAT_START_INDEX = 5
_BACKSPACE_AUTOREPEAT_RANGE_MS = (41.0, 49.0)


def _validate_real_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return float(value)


def validate_seed(seed: Optional[int]) -> Optional[int]:
    """Validate an optional RNG seed (None or non-negative integer, not bool)."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return seed


def _base_key_of(char: str) -> str:
    """Map a character to the physical key used to type it."""
    if char in SHIFTED_CHARS:
        return SHIFTED_CHARS[char]
    return char.lower()


def finger_of(char: str) -> int:
    """Return the finger ID (1-4 left, 7-10 right, 11 thumb, 0 unmapped)."""
    key = _base_key_of(char)
    if key == '\t':
        return TAB_FINGER
    if key in ('\n', '\r'):
        return ENTER_FINGER
    if key == BACKSPACE:
        return BACKSPACE_FINGER
    return FINGER_MAP.get(key, 0)


@dataclass(slots=True)
class KeyTiming:
    """Timing for one key action. All values in milliseconds.

    iki_ms is the interval from the *previous keydown* to this keydown.
    dwell_ms is how long this key is held. The caller derives absolute
    timestamps and the keyup-to-keydown "flight" from these two.

    prev_overlap_ms is non-zero when this keystroke rolls over the previous one:
    the previous key stays down this many milliseconds past *this* key's
    keydown.

    shift_lead_ms is how early Shift goes down before a shifted character when
    acquiring Shift (0.0 when unshifted or continuing a held Shift run).
    shift_lag_ms is how long Shift remains held past a shifted character's
    keyup if released after that character (0.0 when unshifted).
    """

    iki_ms: float
    dwell_ms: float
    prev_overlap_ms: float = 0.0
    shift_lead_ms: float = 0.0
    shift_lag_ms: float = 0.0

    @property
    def rollover(self) -> bool:
        return self.prev_overlap_ms > 0.0


class TimingEngine:
    """Stateful generator of keystroke intervals.

    Each instance owns its own random number generators, so two engines with
    the same seed produce identical streams regardless of what else in the
    process has consumed randomness.
    """

    def __init__(
        self,
        profile: str = "average",
        seed: Optional[int] = None,
        target_autocorrelation: float = DEFAULT_TARGET_AUTOCORRELATION,
        phi: float = AR1_PHI,
        fatigue_rate: float = FATIGUE_RATE,
        warmup_strength: float = WARMUP_STRENGTH,
        familiarity_boost: float = FAMILIARITY_BOOST,
    ):
        spec = get_profile(profile)
        seed = validate_seed(seed)
        phi = _validate_real_number(phi, "phi")
        if not 0.0 < phi < 1.0:
            raise ValueError(f"phi must be in (0, 1), got {phi}")
        target_autocorrelation = _validate_real_number(
            target_autocorrelation, "target_autocorrelation"
        )
        if not 0.0 <= target_autocorrelation < phi:
            raise ValueError(
                f"target_autocorrelation must be in [0, phi); got "
                f"{target_autocorrelation} with phi={phi}. The emitted "
                f"autocorrelation cannot reach the latent persistence."
            )
        fatigue_rate = _validate_real_number(fatigue_rate, "fatigue_rate")
        if not 0.0 <= fatigue_rate <= MAX_FATIGUE_RATE:
            raise ValueError(
                f"fatigue_rate must be finite and in [0, {MAX_FATIGUE_RATE}], "
                f"got {fatigue_rate}"
            )
        warmup_strength = _validate_real_number(warmup_strength, "warmup_strength")
        if not 0.0 <= warmup_strength < 1.0:
            raise ValueError(
                f"warmup_strength must be in [0, 1), got {warmup_strength}"
            )
        familiarity_boost = _validate_real_number(
            familiarity_boost, "familiarity_boost"
        )
        if not 0.0 <= familiarity_boost < 1.0:
            raise ValueError(
                f"familiarity_boost must be in [0, 1), got {familiarity_boost}"
            )

        self.profile = spec.name
        self.profile_spec = spec
        self.multiplier = spec.iki_multiplier
        self.phi = phi
        self.target_autocorrelation = target_autocorrelation
        self.fatigue_rate = fatigue_rate
        self.warmup_strength = warmup_strength
        self.familiarity_boost = familiarity_boost

        # Per-instance RNG. Nothing here touches global random state.
        self._rng = np.random.Generator(np.random.PCG64(seed))

        # Noise scale and exact log-space mean-drift compensation for Gumbel.
        self._sigma_e = spec.sigma_e
        self._var_e = (self._sigma_e * math.pi / math.sqrt(6.0)) ** 2
        self._mu_e = (
            math.lgamma(1.0 - self._sigma_e)
            - self._sigma_e * float(np.euler_gamma)
        )
        burst_sigma_e = 0.45 * self._sigma_e
        self._mu_e_burst = (
            math.lgamma(1.0 - burst_sigma_e)
            - burst_sigma_e * float(np.euler_gamma)
        )

        # Two-timescale AR(1) decomposition whose exact lag-1 persistence is phi:
        # w_fast * phi_fast + w_slow * phi_slow == phi for all phi in (0, 1).
        self._phi_fast = 0.70 * phi
        self._phi_slow = 1.0 - 0.75 * (1.0 - phi)
        self._w_slow = (phi - self._phi_fast) / (self._phi_slow - self._phi_fast)
        self._w_fast = 1.0 - self._w_slow

        # Shifted-Gamma dwell parameters matched to (dwell_mean_ms, dwell_std_ms).
        self._dwell_floor = spec.dwell_floor_ms
        dwell_excess = spec.dwell_mean_ms - spec.dwell_floor_ms
        self._dwell_gamma_k = (dwell_excess / spec.dwell_std_ms) ** 2
        self._dwell_gamma_theta = (spec.dwell_std_ms ** 2) / dwell_excess
        self._dwell_cap = spec.dwell_mean_ms + 4.2 * spec.dwell_std_ms
        self._dwell_ar = 0.0
        self._dwell_ar_innov = _DWELL_AR_SIGMA * math.sqrt(
            1.0 - _DWELL_AR_PHI * _DWELL_AR_PHI
        )

        self.var_a = 0.0
        self.sigma_a = 0.0
        self._a_fast = 0.0
        self._a_slow = 0.0
        self._calibrated = False
        self._steps_taken = 0
        self._solve_latent_variance(
            VAR_LOG_BASE_TYPICAL, RHO_LOG_BASE_TYPICAL, redraw_state=True
        )

        self.prev_key: Optional[str] = None
        self._prev_prev_key: Optional[str] = None
        self._prev_dwell: Optional[float] = None
        self._prev_shifted = False
        self._prev_was_backspace = False
        self._backspace_run_count = 0
        self._prev_finger = 0
        self._prev_key_id: Optional[tuple[str, str]] = None
        self._finger_release_ms: dict[int, float] = {}
        self._finger_key: dict[int, str] = {}
        self._key_release_ms: dict[tuple[str, str], float] = {}

        self._active_ms = 0.0
        self._digraph_counts: dict[str, int] = {}

    @property
    def _a(self) -> float:
        """Current combined two-timescale latent speed state."""
        return self._a_fast + self._a_slow

    def _solve_latent_variance(
        self,
        var_base: float,
        rho_base: float,
        *,
        redraw_state: bool = False,
    ) -> None:
        """Solve the two-timescale AR(1) variance for target_autocorrelation."""
        prev_sigma_a = self.sigma_a
        rho = self.target_autocorrelation
        numerator = rho * (self._var_e + var_base) - rho_base * var_base
        self.var_a = max(0.0, numerator / (self.phi - rho))
        self.sigma_a = math.sqrt(self.var_a)

        self._sigma_fast = math.sqrt(self._w_fast * self.var_a)
        self._sigma_slow = math.sqrt(self._w_slow * self.var_a)
        self._innov_fast = self._sigma_fast * math.sqrt(
            1.0 - self._phi_fast * self._phi_fast
        )
        self._innov_slow = self._sigma_slow * math.sqrt(
            1.0 - self._phi_slow * self._phi_slow
        )

        if self.sigma_a <= 0.0:
            self._a_fast = 0.0
            self._a_slow = 0.0
        elif redraw_state or prev_sigma_a <= 0.0:
            self._a_fast = float(self._rng.normal(0.0, self._sigma_fast))
            self._a_slow = float(self._rng.normal(0.0, self._sigma_slow))
        elif self._steps_taken == 0 and not self._calibrated:
            if self.sigma_a != prev_sigma_a:
                scale = self.sigma_a / prev_sigma_a
                self._a_fast *= scale
                self._a_slow *= scale

    def calibrate(self, chars: Sequence[str]) -> None:
        """Re-solve the latent variance against the text about to be typed.

        Uses O(1)-memory streaming accumulators for variance and lag-1
        autocorrelation, and does not mutate _a mid-stream when already
        calibrated. Does nothing for a sequence too short to estimate from.
        """
        n = 0
        x0 = 0.0
        sum_d = 0.0
        sum_d2 = 0.0
        sum_prod = 0.0
        prev_d = 0.0
        min_x = math.inf
        max_x = -math.inf

        prev: Optional[str] = None
        prev_prev: Optional[str] = None
        prev_shifted = False
        counts: Optional[dict[str, int]] = (
            {} if self.familiarity_boost > 0.0 else None
        )

        for char in chars:
            if char == BACKSPACE:
                if prev is not None:
                    x = math.log(BASE_DELAY_SAME_HAND_DIFF_FINGER)
                    if n == 0:
                        x0 = x
                        d = 0.0
                        min_x = x
                        max_x = x
                    else:
                        d = x - x0
                        if x < min_x:
                            min_x = x
                        if x > max_x:
                            max_x = x
                        sum_prod += prev_d * d
                    sum_d += d
                    sum_d2 += d * d
                    prev_d = d
                    n += 1
                prev_prev = None
                prev = None
                prev_shifted = False
                continue

            if prev is not None:
                x = math.log(
                    self._effective_base(
                        prev,
                        char,
                        counts,
                        prev_prev_char=prev_prev,
                        prev_shifted=prev_shifted,
                    )
                )
                if n == 0:
                    x0 = x
                    d = 0.0
                    min_x = x
                    max_x = x
                else:
                    d = x - x0
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    sum_prod += prev_d * d
                sum_d += d
                sum_d2 += d * d
                prev_d = d
                n += 1

                if counts is not None:
                    digraph = self._base_key(prev) + self._base_key(char)
                    counts[digraph] = counts.get(digraph, 0) + 1

            prev_prev = prev
            prev = char
            prev_shifted = self._needs_shift(char)

        if n < MIN_CALIBRATION_DIGRAPHS:
            return

        if min_x == max_x:
            # Constant base-delay sequence has zero variance and autocorrelation.
            self._solve_latent_variance(0.0, 0.0, redraw_state=False)
            self._calibrated = True
            return

        mean_d = sum_d / n
        ss = sum_d2 - n * mean_d * mean_d
        if ss <= 0.0:
            self._solve_latent_variance(0.0, 0.0, redraw_state=False)
            self._calibrated = True
            return

        var_base = ss / n
        cov_num = sum_prod - mean_d * (2.0 * sum_d - prev_d) + (n - 1) * mean_d * mean_d
        rho_base = max(-1.0, min(1.0, cov_num / ss))

        self._solve_latent_variance(var_base, rho_base, redraw_state=False)
        self._calibrated = True

    # -- keyboard helpers ----------------------------------------------------

    @staticmethod
    def _base_key(char: str) -> str:
        """Map a character to the physical key used to type it."""
        return _base_key_of(char)

    @staticmethod
    def _needs_shift(char: str) -> bool:
        return char in SHIFTED_CHARS or (len(char) == 1 and "A" <= char <= "Z")

    def _hand(self, char: str) -> str:
        key = self._base_key(char)
        if key == ' ':
            return "thumb"
        if key == '\t':
            return "left"
        if key in ('\n', '\r', BACKSPACE):
            return "right"
        if key in LEFT_HAND_KEYS:
            return "left"
        if key in RIGHT_HAND_KEYS:
            return "right"
        return "unknown"

    def finger_of(self, char: str) -> int:
        """Return the finger ID for `char` (1-4 left, 7-10 right, 11 thumb, 0 unknown)."""
        return finger_of(char)

    def _finger(self, char: str) -> int:
        return finger_of(char)

    def _base_delay(self, prev_char: str, char: str) -> float:
        """Salthouse (1986) digraph classification (exact 4 baseline constants)."""
        p_hand, c_hand = self._hand(prev_char), self._hand(char)

        if p_hand == "thumb" or c_hand == "thumb":
            return BASE_DELAY_SPACE

        if p_hand == "unknown" or c_hand == "unknown":
            return BASE_DELAY_SAME_HAND_DIFF_FINGER

        if p_hand != c_hand:
            return BASE_DELAY_ALTERNATE_HAND

        p_finger, c_finger = self._finger(prev_char), self._finger(char)
        if p_finger == c_finger and p_finger != 0:
            return BASE_DELAY_SAME_FINGER

        return BASE_DELAY_SAME_HAND_DIFF_FINGER

    def _row_reach_penalty(
        self,
        prev_pos: Optional[tuple[int, int]],
        curr_pos: Optional[tuple[int, int]],
        curr_key: str,
    ) -> float:
        """Extra reach cost (as a fraction) for the target key's row/column."""
        if curr_pos is None:
            return 0.0
        row, col = curr_pos
        if row == 2:
            if col >= 12:  # Enter
                return 0.10
            if col in (5, 6):  # inner index reach g, h
                return 0.02
            return 0.0
        if row == 1:
            if col == 0 or col >= 11:  # Tab, [, ], \
                return 0.12
            return 0.03
        if row == 3:
            return 0.06
        if row == 0:
            if curr_key == BACKSPACE:
                return 0.16
            # Digit-run adaptation: staying on the number row avoids a fresh reach.
            if prev_pos is not None and prev_pos[0] == 0:
                return 0.04
            return 0.18
        return 0.0

    def _dwell_class_multiplier(
        self,
        char: str,
        *,
        is_backspace: bool,
        bs_index: int,
    ) -> float:
        """Key-class dwell multiplier centered near 1.0 on English prose."""
        if is_backspace:
            if bs_index >= 1:
                return _BACKSPACE_BURST_DWELL_FACTOR
            return _DWELL_CLASS_MULTIPLIERS["backspace"]

        key = self._base_key(char)
        if key == ' ':
            return _DWELL_CLASS_MULTIPLIERS["space"]
        if key in ('\n', '\r'):
            return _DWELL_CLASS_MULTIPLIERS["enter"]
        if key == BACKSPACE:
            # Literal U+0008 typed as text (not a delete action).
            return _DWELL_CLASS_MULTIPLIERS["top_bottom"]

        pos = KEY_POSITIONS.get(key)
        if pos is None:
            return _DWELL_CLASS_MULTIPLIERS["top_bottom"]
        row, _col = pos
        if row == 0 or char in SHIFTED_CHARS:
            return _DWELL_CLASS_MULTIPLIERS["number_sym"]

        finger = finger_of(char)
        if finger in _PINKY_FINGERS:
            return _DWELL_CLASS_MULTIPLIERS["pinky"]
        if key in _HOME_ROW_CENTER_KEYS:
            return _DWELL_CLASS_MULTIPLIERS["home_row"]
        return _DWELL_CLASS_MULTIPLIERS["top_bottom"]

    # -- sampling ------------------------------------------------------------

    def _advance_latent_speed(self) -> float:
        """Step the two-timescale AR(1) latent speed process."""
        if self.sigma_a <= 0.0:
            return 0.0
        self._a_fast = self._phi_fast * self._a_fast + float(
            self._rng.normal(0.0, self._innov_fast)
        )
        self._a_slow = self._phi_slow * self._a_slow + float(
            self._rng.normal(0.0, self._innov_slow)
        )
        return self._a_fast + self._a_slow

    def _sample_noise(self) -> float:
        """Centred Gumbel noise in log space (mean zero, scale profile.sigma_e)."""
        raw = float(self._rng.gumbel(0.0, self._sigma_e))
        return raw - self._sigma_e * float(np.euler_gamma)

    def _sample_dwell(self) -> float:
        """Shifted-Gamma dwell matched to (dwell_mean_ms, dwell_std_ms) above floor."""
        excess = float(
            self._rng.gamma(self._dwell_gamma_k, self._dwell_gamma_theta)
        )
        return self._dwell_floor + max(1e-6, excess)

    def _sample_shift_interval(self, bounds: tuple[float, float]) -> float:
        """Sample a smooth right-skewed Shift lead/lag inside `bounds`."""
        lo, hi = bounds
        if hi <= lo:
            return float(lo)
        return float(lo + (hi - lo) * float(self._rng.beta(2.0, 2.8)))

    def _rolls_over(self, prev_char: str, char: str) -> bool:
        p_hand, c_hand = self._hand(prev_char), self._hand(char)
        if "unknown" in (p_hand, c_hand):
            return False
        if p_hand == c_hand:
            return False
        return bool(self._rng.random() < self.profile_spec.rollover_prob)

    # -- public API ----------------------------------------------------------

    def reset_context(self) -> None:
        """Forget the previous key, Shift hold, and backspace-burst state.

        Called after a pause long enough that the previous keystroke no longer
        influences the next one - a session gap, or a deliberate think pause.
        The latent speed state is deliberately *not* reset: typing speed
        persists across a short pause.
        """
        self.prev_key = None
        self._prev_prev_key = None
        self._prev_dwell = None
        self._prev_shifted = False
        self._prev_was_backspace = False
        self._backspace_run_count = 0
        self._prev_finger = 0
        self._prev_key_id = None
        self._finger_release_ms.clear()
        self._finger_key.clear()
        self._key_release_ms.clear()

    def reset_speed(self) -> None:
        """Redraw the latent speed from its stationary distribution."""
        if self.sigma_a > 0.0:
            self._a_fast = float(self._rng.normal(0.0, self._sigma_fast))
            self._a_slow = float(self._rng.normal(0.0, self._sigma_slow))
        else:
            self._a_fast = 0.0
            self._a_slow = 0.0
        self._dwell_ar = 0.0
        self._active_ms = 0.0
        self._prev_finger = 0
        self._prev_key_id = None
        self._finger_release_ms.clear()
        self._finger_key.clear()
        self._key_release_ms.clear()

    def _effective_base(
        self,
        prev_char: str,
        char: str,
        seen: Optional[Union[set[str], dict[str, int]]] = None,
        *,
        prev_prev_char: Optional[str] = None,
        prev_shifted: Optional[bool] = None,
    ) -> float:
        """Base interval for a digraph with full QWERTY geometry, lexical, and Shift effects."""
        # CRLF ("\r\n") represents a single physical Enter press encoded as
        # two code points; avoid applying a same-finger Enter-to-Enter penalty.
        if prev_char == "\r" and char == "\n":
            return BASE_DELAY_SPACE * 0.5

        spec = self.profile_spec
        base = self._base_delay(prev_char, char)

        p_key = self._base_key(prev_char)
        c_key = self._base_key(char)
        p_hand = self._hand(prev_char)
        c_hand = self._hand(char)
        p_finger = self._finger(prev_char)
        c_finger = self._finger(char)
        p_pos = KEY_POSITIONS.get(p_key)
        c_pos = KEY_POSITIONS.get(c_key)

        # Spacebar word-onset asymmetry vs non-space hand/finger biomechanics.
        if p_hand == "thumb" or c_hand == "thumb":
            if p_key == ' ' and c_key == ' ':
                base *= _DOUBLE_SPACE_FACTOR
            elif c_key == ' ':
                base *= _WORD_TO_SPACE_FACTOR
            else:
                base *= _SPACE_TO_WORD_FACTOR
        elif p_hand != "unknown" and c_hand != "unknown":
            if p_hand != c_hand:
                base *= spec.hand_alt_factor
            elif p_finger == c_finger and p_finger != 0:
                if p_key == c_key:
                    base *= _SAME_KEY_REPEAT_FACTOR
                elif p_pos is not None and c_pos is not None:
                    row_diff = abs(p_pos[0] - c_pos[0])
                    col_diff = abs(p_pos[1] - c_pos[1])
                    if row_diff == 0:
                        base *= 1.0 + 0.04 * min(col_diff, 2)
                    elif row_diff == 1:
                        base *= 1.06 + 0.02 * min(col_diff, 2)
                    elif row_diff == 2:
                        base *= 1.20 + 0.02 * min(col_diff, 2)
                    else:
                        base *= 1.34 + 0.02 * min(col_diff, 2)
            elif p_finger != 0 and c_finger != 0:
                # Inward vs outward same-hand roll asymmetry.
                inward = (
                    (p_hand == "left" and c_finger > p_finger)
                    or (p_hand == "right" and c_finger < p_finger)
                )
                base *= _INWARD_ROLL_FACTOR if inward else _OUTWARD_ROLL_FACTOR

        # Row-reach penalty (with digit-run adaptation) scaled by skill.
        reach_pen = self._row_reach_penalty(p_pos, c_pos, c_key)
        if reach_pen > 0.0:
            base *= 1.0 + reach_pen * spec.row_reach_scale

        # Pinky / ring finger weakness penalty on the target key.
        finger_scale = 0.5 + 0.5 * spec.row_reach_scale
        if c_finger in _PINKY_FINGERS:
            base *= 1.0 + 0.07 * finger_scale
        elif c_finger in _RING_FINGERS:
            base *= 1.0 + 0.03 * finger_scale

        # Graded bigram tiers + top English trigrams scaled by bigram_boost_scale.
        digraph = p_key + c_key
        boost_scale = spec.bigram_boost_scale
        if digraph in BIGRAM_TIER_1:
            base *= 1.0 - min(0.48, _BIGRAM_BOOST_TIER_1 * boost_scale)
        elif digraph in BIGRAM_TIER_2:
            base *= 1.0 - min(0.38, _BIGRAM_BOOST_TIER_2 * boost_scale)
        elif digraph in BIGRAM_TIER_3:
            base *= 1.0 - min(0.24, _BIGRAM_BOOST_TIER_3 * boost_scale)

        if prev_prev_char is not None:
            trigram = self._base_key(prev_prev_char) + digraph
            if trigram in COMMON_TRIGRAMS:
                base *= 1.0 - min(0.15, _TRIGRAM_BOOST * boost_scale)

        # Shift continuity: acquisition penalty, continuous-hold discount, release cost.
        curr_shifted = self._needs_shift(char)
        prev_was_shifted = (
            self._needs_shift(prev_char) if prev_shifted is None else prev_shifted
        )
        if curr_shifted:
            base *= _SHIFT_HOLD_FACTOR if prev_was_shifted else spec.shift_penalty
        elif prev_was_shifted:
            base *= _SHIFT_RELEASE_FACTOR

        # Familiarity speedup: exact full boost for set callers (backwards
        # compatibility), smooth graded approach for dict repetition counts.
        if seen is not None and self.familiarity_boost > 0.0:
            if isinstance(seen, dict):
                count = seen.get(digraph, 0)
                if count > 0:
                    graded = self.familiarity_boost * (1.0 - 0.5 ** count)
                    base *= 1.0 - graded
            elif digraph in seen:
                base *= 1.0 - self.familiarity_boost

        return base

    def _within_document_factor(self) -> float:
        """Warmup and fatigue multiplier for the next interval."""
        factor = 1.0
        if self.warmup_strength > 0.0:
            factor *= 1.0 + self.warmup_strength * math.exp(
                -self._active_ms / WARMUP_TAU_MS
            )
        if self.fatigue_rate > 0.0:
            factor *= 1.0 + self.fatigue_rate * (self._active_ms / 600_000.0)
        return min(factor, MAX_WITHIN_DOC_MULTIPLIER)

    def next_keystroke(
        self,
        char: str,
        *,
        is_backspace: Optional[bool] = None,
        role: Optional[str] = None,
        tag: Optional[str] = None,
        run_index: int = 0,
        run_length: int = 1,
    ) -> KeyTiming:
        """Timing for typing `char` given everything typed so far."""
        del role, tag  # Reserved for caller context; timing uses run/key state.
        if isinstance(run_index, bool) or not isinstance(run_index, int) or run_index < 0:
            raise ValueError(f"run_index must be a non-negative integer, got {run_index!r}")
        if isinstance(run_length, bool) or not isinstance(run_length, int) or run_length < 1:
            raise ValueError(f"run_length must be a positive integer, got {run_length!r}")

        spec = self.profile_spec
        effective_is_backspace = (
            (char == BACKSPACE) if is_backspace is None else bool(is_backspace)
        )
        literal_bs_char = (not effective_is_backspace) and (char == BACKSPACE)

        # Track consecutive backspace bursts for both explicit run_index callers
        # and legacy 1-argument callers.
        just_finished_backspace = False
        bs_index = 0
        if effective_is_backspace:
            if run_index > 0:
                bs_index = run_index
                self._backspace_run_count = run_index + 1
            elif run_length > 1:
                bs_index = 0
                self._backspace_run_count = 1
            elif self._prev_was_backspace:
                bs_index = self._backspace_run_count
                self._backspace_run_count += 1
            else:
                bs_index = 0
                self._backspace_run_count = 1
        else:
            just_finished_backspace = self._prev_was_backspace
            self._backspace_run_count = 0

        a = self._advance_latent_speed()
        e = self._sample_noise()

        # Check OS auto-repeat regime for long revision wipes.
        brake_tail = 2 if run_length >= 9 else 1
        in_autorepeat = (
            effective_is_backspace
            and run_length >= _BACKSPACE_AUTOREPEAT_MIN_RUN
            and bs_index >= _BACKSPACE_AUTOREPEAT_START_INDEX
            and bs_index < run_length - brake_tail
        )
        in_autorepeat_brake = (
            effective_is_backspace
            and run_length >= _BACKSPACE_AUTOREPEAT_MIN_RUN
            and bs_index >= max(_BACKSPACE_AUTOREPEAT_START_INDEX, run_length - brake_tail)
        )

        within_doc = self._within_document_factor()
        curr_shifted = (not effective_is_backspace) and self._needs_shift(char)
        cur_f = (
            0
            if literal_bs_char
            else (BACKSPACE_FINGER if effective_is_backspace else self._finger(char))
        )
        cur_phys = BACKSPACE if effective_is_backspace else self._base_key(char)
        if effective_is_backspace:
            cur_key_id: tuple[str, str] = ("backspace", "")
        else:
            phys_char = (
                char.lower()
                if "A" <= char <= "Z"
                else SHIFTED_CHARS.get(char, char)
            )
            cur_key_id = ("key", phys_char)

        if in_autorepeat:
            lo_ar, hi_ar = _BACKSPACE_AUTOREPEAT_RANGE_MS
            iki = float(self._rng.uniform(lo_ar, hi_ar))
            # Hardware repeat: short hold near floor so adjacent repeats never
            # clip below dwell_floor_ms in pipeline.py.
            dwell = self._dwell_floor + float(self._rng.uniform(0.5, 3.0))
            shift_lead_ms = 0.0
            shift_lag_ms = 0.0
            overlap = 0.0
        else:
            if effective_is_backspace and bs_index >= 1:
                # Rapid rhythmic tapping burst anchored on Backspace; factor
                # encodes full profile scaling (~220 ms novice -> ~104 ms expert).
                burst_base = (
                    BASE_DELAY_SAME_FINGER
                    * WPM_CALIBRATION
                    * spec.backspace_burst_factor
                )
                if in_autorepeat_brake:
                    remaining = max(0, run_length - 1 - bs_index)
                    burst_base *= 1.32 if remaining == 0 else 1.14
                # Tighter motor variance during repetitive Backspace tapping.
                var_burst_a = 0.09 * self.var_a
                log_burst = max(
                    -_MAX_LOG_IKI,
                    min(
                        _MAX_LOG_IKI,
                        math.log(burst_base)
                        + (0.30 * a - 0.5 * var_burst_a)
                        + (0.45 * e - self._mu_e_burst),
                    ),
                )
                iki = math.exp(log_burst) * within_doc
            else:
                if literal_bs_char:
                    base = BASE_DELAY_SAME_HAND_DIFF_FINGER
                elif self.prev_key is None:
                    base = BASE_DELAY_SAME_HAND_DIFF_FINGER
                    if effective_is_backspace:
                        base *= 1.0 + 0.16 * spec.row_reach_scale
                    elif curr_shifted:
                        base *= spec.shift_penalty
                else:
                    base = self._effective_base(
                        self.prev_key,
                        char,
                        self._digraph_counts,
                        prev_prev_char=self._prev_prev_key,
                        prev_shifted=self._prev_shifted,
                    )
                    if self.familiarity_boost > 0.0 and not effective_is_backspace:
                        digraph = self._base_key(self.prev_key) + self._base_key(char)
                        self._digraph_counts[digraph] = (
                            self._digraph_counts.get(digraph, 0) + 1
                        )

                # Post-correction return-to-home slowing on first resumed char.
                if just_finished_backspace:
                    base *= 1.22 + 0.10 * spec.row_reach_scale

                # Clamp exponent before math.exp so extreme autocorrelation
                # targets close to phi never overflow or emit inf/NaN.
                log_iki = max(
                    -_MAX_LOG_IKI,
                    min(
                        _MAX_LOG_IKI,
                        math.log(base)
                        + (a - 0.5 * self.var_a)
                        + (e - self._mu_e),
                    ),
                )
                iki = math.exp(log_iki)
                iki *= (
                    self.multiplier
                    * _PROFILE_WPM_NORM[self.profile]
                    * WPM_CALIBRATION
                    * within_doc
                )

            # Enforce physical same-finger and same-key flight clearance across
            # both adjacent and non-adjacent presses so pipeline.py never clips
            # an earlier key's dwell below dwell_floor_ms.
            if cur_f > 0:
                prev_rel = self._finger_release_ms.get(cur_f)
                if prev_rel is not None:
                    prev_f_key = self._finger_key.get(cur_f)
                    is_same_key = (
                        prev_f_key == cur_phys
                        or (prev_f_key == "\r" and cur_phys == "\n")
                    )
                    if prev_f_key is not None and not is_same_key:
                        min_flight = spec.min_same_finger_flight_ms
                    else:
                        min_flight = 0.5 * spec.min_same_finger_flight_ms
                    min_clear = prev_rel - self._active_ms + min_flight
                    if iki < min_clear:
                        iki = min_clear

            prev_key_rel = self._key_release_ms.get(cur_key_id)
            if prev_key_rel is not None:
                min_clear_key = (
                    prev_key_rel
                    - self._active_ms
                    + 0.5 * spec.min_same_finger_flight_ms
                )
                if iki < min_clear_key:
                    iki = min_clear_key

            iki = min(MAX_MOTOR_IKI_MS, max(MIN_IKI_MS, iki))

            # Shifted-Gamma dwell with key-class modulation, weak AR(1), and
            # mild coupling to the latent tempo state.
            raw_dwell = self._sample_dwell()
            self._dwell_ar = _DWELL_AR_PHI * self._dwell_ar + float(
                self._rng.normal(0.0, self._dwell_ar_innov)
            )
            clamped_a = max(-0.8, min(0.8, a))
            var_mod = (
                _DWELL_AR_SIGMA * _DWELL_AR_SIGMA
                + (_DWELL_PACE_COUPLING * _DWELL_PACE_COUPLING)
                * min(self.var_a, 0.25)
            )
            log_mod = max(
                -0.35,
                min(
                    0.35,
                    self._dwell_ar
                    + _DWELL_PACE_COUPLING * clamped_a
                    - 0.5 * var_mod,
                ),
            )
            class_mult = self._dwell_class_multiplier(
                char, is_backspace=effective_is_backspace, bs_index=bs_index
            )
            excess = (raw_dwell - self._dwell_floor) * class_mult * math.exp(log_mod)
            dwell = min(self._dwell_cap, self._dwell_floor + max(1e-6, excess))

            # Shift chord lead and lag on Shift transitions.
            if curr_shifted:
                shift_lead_ms = (
                    0.0
                    if self._prev_shifted
                    else self._sample_shift_interval(spec.shift_lead_range_ms)
                )
                shift_lag_ms = self._sample_shift_interval(spec.shift_lag_range_ms)
            else:
                shift_lead_ms = 0.0
                shift_lag_ms = 0.0

            # Opposite-hand / thumb rollover overlap.
            overlap = 0.0
            if (
                not effective_is_backspace
                and not literal_bs_char
                and self.prev_key is not None
                and self._prev_dwell is not None
            ):
                reach = iki - self._prev_dwell
                if 0.0 < reach <= ROLLOVER_REACH_MS and self._rolls_over(
                    self.prev_key, char
                ):
                    lo, hi = spec.rollover_overlap_range
                    overlap = float(self._rng.uniform(lo, hi))

        next_active_ms = self._active_ms + iki
        if overlap > 0.0:
            extended_rel = next_active_ms + overlap
            if self._prev_finger > 0:
                old_rel = self._finger_release_ms.get(self._prev_finger)
                if old_rel is None or extended_rel > old_rel:
                    self._finger_release_ms[self._prev_finger] = extended_rel
            if self._prev_key_id is not None:
                old_krel = self._key_release_ms.get(self._prev_key_id)
                if old_krel is None or extended_rel > old_krel:
                    self._key_release_ms[self._prev_key_id] = extended_rel
        if cur_f > 0:
            self._finger_release_ms[cur_f] = next_active_ms + dwell
            self._finger_key[cur_f] = cur_phys
        self._key_release_ms[cur_key_id] = next_active_ms + dwell

        if literal_bs_char:
            self._prev_prev_key = None
            self.prev_key = None
        else:
            self._prev_prev_key = self.prev_key
            self.prev_key = BACKSPACE if effective_is_backspace else char
        self._prev_dwell = dwell
        self._prev_shifted = curr_shifted
        self._prev_was_backspace = effective_is_backspace
        self._prev_finger = cur_f
        self._prev_key_id = cur_key_id
        self._active_ms = next_active_ms
        self._steps_taken += 1
        return KeyTiming(
            iki_ms=iki,
            dwell_ms=dwell,
            prev_overlap_ms=overlap,
            shift_lead_ms=shift_lead_ms,
            shift_lag_ms=shift_lag_ms,
        )
