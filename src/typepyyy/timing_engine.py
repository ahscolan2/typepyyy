"""
Project Typepyyy - Timing Engine

Generates micro-level keystroke timing (inter-key intervals and dwell times)
for a stream of key actions.

The engine is *stateful*: it models a latent "current speed" that drifts slowly
over time, so consecutive keystrokes are correlated rather than independent.
It does not own a clock - it reports intervals, and the caller (pipeline.py)
accumulates them into absolute timestamps. This keeps a single source of truth
for time.

Timing model, per keystroke i:

    log(iki_i) = log(base_delay(prev_key, key)) + a_i + e_i

    a_i = phi * a_{i-1} + innovation      (AR(1) latent speed, stationary sd = SIGMA_A)
    e_i ~ centred Gumbel with scale SIGMA_E   (right-skewed noise, per Migdal &
                                               Rosenberger 2019)

Working in log space keeps intervals positive without clamping and makes the
autocorrelation of the emitted series analytically tractable: the lag-1
autocorrelation of log(iki) is approximately

    rho = phi * var(a) / (var(a) + var(e) + var(log base_delay))

which is why SIGMA_A is solved for a *target* rho rather than set by hand.

On top of the stationary model, three within-document dynamics multiply the
emitted interval: a warmup decay over roughly the first minute, a slow fatigue
drift upward with elapsed active-typing time, and a familiarity speedup on
digraphs already typed in this document. Familiarity is applied inside the
base delay, so calibrate() measures - and the latent-variance solve accounts
for - the mix of first-time and repeated digraphs actually being typed; the
other two are slow multiplicative trends that leave the calibration intact.
Their magnitudes are model choices (see the constants below), and each can be
set to zero independently.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

# --- Configuration Constants (Research Baselines) ---

# Salthouse (1986) digraph baselines, in ms.
BASE_DELAY_ALTERNATE_HAND = 136.0
BASE_DELAY_SAME_HAND_DIFF_FINGER = 168.0
BASE_DELAY_SAME_FINGER = 218.0

# Space bar is struck with a thumb and overlaps well with either hand.
BASE_DELAY_SPACE = 120.0

# Dhakal et al. CHI 2018.
DWELL_MEAN = 116.0
DWELL_STD = 20.0
DWELL_FLOOR = 40.0

# Target mean typing speed for profile="average", Dhakal et al. CHI 2018.
TARGET_WPM_AVERAGE = 52.0

# Multiplicative noise on the inter-key interval, in log space.
# SIGMA_E is the scale of the Gumbel term; SIGMA_A is solved from the target
# autocorrelation in __init__.
SIGMA_E = 0.22
AR1_PHI = 0.90
DEFAULT_TARGET_AUTOCORRELATION = 0.35

# Variance and lag-1 autocorrelation of log(base_delay) over ordinary English
# text, measured empirically across the digraph mix of a large English sample.
#
# These are fallbacks. calibrate() replaces them with the values measured on
# the text actually being typed.
VAR_LOG_BASE_TYPICAL = 0.0727
RHO_LOG_BASE_TYPICAL = 0.1534

# Physical bounds on a single motor inter-key interval, ms. MIN_IKI_MS reflects
# physical key travel; MAX_MOTOR_IKI_MS bounds extreme parameter combinations
# (e.g. target_autocorrelation very close to phi or high fatigue) so motor
# intervals stay finite and never explode into multi-hour silences or overflow.
MIN_IKI_MS = 15.0
MAX_MOTOR_IKI_MS = 60_000.0
_MAX_LOG_IKI = 20.0

# Bigram speedup.
SPEED_BOOST_BIGRAM = 0.4
COMMON_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
}

# Profile multipliers. Applied to both inter-key intervals and key dwells
# (with dwells always floored at DWELL_FLOOR); `average` is 1.0 by definition
# and the others are relative.
PROFILE_MULTIPLIERS = {
    "slow": 1.5,
    "average": 1.0,
    "fast": 0.7,
}

# Global scale factor applied to every inter-key interval so that
# profile="average" lands near TARGET_WPM_AVERAGE on ordinary English prose.
# Derived empirically with the default within-document dynamics enabled.
# See tests/test_timing_engine.py::test_average_profile_types_at_the_target_rate.
WPM_CALIBRATION = 1.7727

# Probability that an *eligible* opposite-hand digraph is rolled over (the next
# key goes down before the previous comes up).
ROLLOVER_PROBABILITY = 0.30

# Rollover is only physically meaningful when the previous key is still nearly
# down as the next arrives.
ROLLOVER_REACH_MS = 40.0

# How far the previous key stays down past the next keydown, in ms.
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

# Familiarity: a digraph already typed in this document runs this fraction
# faster on each repetition. The cache is document-level, so it persists
# across the session gaps that reset the other two clocks. 0 disables it.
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

# Cost of the extra Shift press, as a multiplier on the inter-key interval.
SHIFT_PENALTY = 1.18

# Tab is left-pinky; Enter and Backspace are right-pinky reaches.
TAB_FINGER = 1
ENTER_FINGER = 10
BACKSPACE_FINGER = 10

# Backspace is represented in the keystroke stream by this character.
BACKSPACE = "\b"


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


@dataclass
class KeyTiming:
    """Timing for one key action. All values in milliseconds.

    iki_ms is the interval from the *previous keydown* to this keydown.
    dwell_ms is how long this key is held. The caller derives absolute
    timestamps and the keyup-to-keydown "flight" from these two.

    prev_overlap_ms is non-zero when this keystroke rolls over the previous one:
    the previous key stays down this many milliseconds past *this* key's
    keydown.
    """

    iki_ms: float
    dwell_ms: float
    prev_overlap_ms: float = 0.0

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
        if profile not in PROFILE_MULTIPLIERS:
            raise ValueError(
                f"unknown profile {profile!r}; expected one of "
                f"{sorted(PROFILE_MULTIPLIERS)}"
            )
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

        self.profile = profile
        self.multiplier = PROFILE_MULTIPLIERS[profile]
        self.phi = phi
        self.target_autocorrelation = target_autocorrelation
        self.fatigue_rate = fatigue_rate
        self.warmup_strength = warmup_strength
        self.familiarity_boost = familiarity_boost

        # Per-instance RNGs. Nothing here touches the global random state.
        self._rng = np.random.Generator(np.random.PCG64(seed))

        self._var_e = (SIGMA_E * math.pi / math.sqrt(6.0)) ** 2
        self._solve_latent_variance(VAR_LOG_BASE_TYPICAL, RHO_LOG_BASE_TYPICAL)

        self.prev_key: Optional[str] = None
        self._prev_dwell: Optional[float] = None

        self._active_ms = 0.0
        self._familiar_digraphs: set[str] = set()

    def _solve_latent_variance(self, var_base: float, rho_base: float) -> None:
        """Set the AR(1) variance that yields the target autocorrelation."""
        rho = self.target_autocorrelation
        numerator = rho * (self._var_e + var_base) - rho_base * var_base
        self.var_a = max(0.0, numerator / (self.phi - rho))
        self.sigma_a = math.sqrt(self.var_a)

        self._innovation_sd = self.sigma_a * math.sqrt(1.0 - self.phi * self.phi)

        self._a = (
            float(self._rng.normal(0.0, self.sigma_a)) if self.sigma_a > 0.0 else 0.0
        )

    def calibrate(self, chars: Sequence[str]) -> None:
        """Re-solve the latent variance against the text about to be typed.

        Call before generating. Does nothing for a sequence too short to
        estimate from.
        """
        logs = []
        prev: Optional[str] = None
        seen: set[str] = set()
        for char in chars:
            if prev is not None:
                logs.append(math.log(self._effective_base(prev, char, seen)))
                if self.familiarity_boost > 0.0:
                    seen.add(self._base_key(prev) + self._base_key(char))
            prev = char

        if len(logs) < 30:
            return

        if min(logs) == max(logs):
            # Constant base-delay sequence has zero variance and autocorrelation.
            self._solve_latent_variance(0.0, 0.0)
            return

        mean = math.fsum(logs) / len(logs)
        ss = math.fsum((x - mean) ** 2 for x in logs)
        var_base = ss / len(logs)
        if var_base <= 0.0:
            self._solve_latent_variance(0.0, 0.0)
            return

        rho_base = (
            math.fsum(
                (logs[i] - mean) * (logs[i + 1] - mean)
                for i in range(len(logs) - 1)
            )
            / ss
        )

        self._solve_latent_variance(var_base, rho_base)

    # -- keyboard helpers ----------------------------------------------------

    @staticmethod
    def _base_key(char: str) -> str:
        """Map a character to the physical key used to type it."""
        if char in SHIFTED_CHARS:
            return SHIFTED_CHARS[char]
        return char.lower()

    @staticmethod
    def _needs_shift(char: str) -> bool:
        return char in SHIFTED_CHARS or (len(char) == 1 and char.isupper())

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

    def _finger(self, char: str) -> int:
        key = self._base_key(char)
        if key == '\t':
            return TAB_FINGER
        if key in ('\n', '\r'):
            return ENTER_FINGER
        if key == BACKSPACE:
            return BACKSPACE_FINGER
        return FINGER_MAP.get(key, 0)

    def _base_delay(self, prev_char: str, char: str) -> float:
        """Salthouse (1986) digraph classification."""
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

    # -- sampling ------------------------------------------------------------

    def _advance_latent_speed(self) -> float:
        """Step the AR(1) latent speed process and return its current value."""
        if self.sigma_a <= 0.0:
            return 0.0
        self._a = self.phi * self._a + float(
            self._rng.normal(0.0, self._innovation_sd)
        )
        return self._a

    def _sample_noise(self) -> float:
        """Centred Gumbel noise in log space (mean zero, scale SIGMA_E)."""
        raw = float(self._rng.gumbel(0.0, SIGMA_E))
        return raw - SIGMA_E * np.euler_gamma

    def _sample_dwell(self) -> float:
        """Dwell time, N(116, 20) truncated below at 40ms (Dhakal et al.)."""
        for _ in range(16):
            dwell = float(self._rng.normal(DWELL_MEAN, DWELL_STD))
            if dwell >= DWELL_FLOOR:
                return dwell
        return DWELL_FLOOR

    def _rolls_over(self, prev_char: str, char: str) -> bool:
        p_hand, c_hand = self._hand(prev_char), self._hand(char)
        if "unknown" in (p_hand, c_hand):
            return False
        if p_hand == c_hand:
            return False
        return bool(self._rng.random() < ROLLOVER_PROBABILITY)

    # -- public API ----------------------------------------------------------

    def reset_context(self) -> None:
        """Forget the previous key.

        Called after a pause long enough that the previous keystroke no longer
        influences the next one - a session gap, or a deliberate think pause.
        The latent speed state is deliberately *not* reset: typing speed
        persists across a short pause.
        """
        self.prev_key = None
        self._prev_dwell = None

    def reset_speed(self) -> None:
        """Redraw the latent speed from its stationary distribution."""
        self._a = float(self._rng.normal(0.0, self.sigma_a)) if self.sigma_a > 0 else 0.0
        self._active_ms = 0.0

    def _effective_base(
        self, prev_char: str, char: str, seen: Optional[set] = None
    ) -> float:
        """Base interval for a digraph, including bigram and shift effects."""
        base = self._base_delay(prev_char, char)
        digraph = self._base_key(prev_char) + self._base_key(char)
        if digraph in COMMON_BIGRAMS:
            base *= (1.0 - SPEED_BOOST_BIGRAM)
        if self._needs_shift(char):
            base *= SHIFT_PENALTY
        if seen is not None and digraph in seen:
            base *= (1.0 - self.familiarity_boost)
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

    def next_keystroke(self, char: str) -> KeyTiming:
        """Timing for typing `char` given everything typed so far."""
        a = self._advance_latent_speed()
        e = self._sample_noise()

        if self.prev_key is None:
            base = BASE_DELAY_SAME_HAND_DIFF_FINGER
            if self._needs_shift(char):
                base *= SHIFT_PENALTY
        else:
            base = self._effective_base(
                self.prev_key, char, self._familiar_digraphs
            )
            if self.familiarity_boost > 0.0:
                self._familiar_digraphs.add(
                    self._base_key(self.prev_key) + self._base_key(char)
                )

        # Clamp exponent before math.exp so extreme autocorrelation targets
        # close to phi never raise OverflowError or emit inf/NaN timestamps.
        log_iki = max(-_MAX_LOG_IKI, min(_MAX_LOG_IKI, math.log(base) + a + e))
        iki = math.exp(log_iki)
        iki *= self.multiplier * WPM_CALIBRATION * self._within_document_factor()
        iki = min(MAX_MOTOR_IKI_MS, max(MIN_IKI_MS, iki))

        dwell = max(DWELL_FLOOR, self._sample_dwell() * self.multiplier)

        overlap = 0.0
        if self.prev_key is not None and self._prev_dwell is not None:
            reach = iki - self._prev_dwell
            if 0.0 < reach <= ROLLOVER_REACH_MS and self._rolls_over(
                self.prev_key, char
            ):
                lo, hi = ROLLOVER_OVERLAP_RANGE
                overlap = float(self._rng.uniform(lo, hi))

        self.prev_key = char
        self._prev_dwell = dwell
        self._active_ms += iki
        return KeyTiming(iki_ms=iki, dwell_ms=dwell, prev_overlap_ms=overlap)
