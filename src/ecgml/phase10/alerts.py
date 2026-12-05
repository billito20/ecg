"""Event policy shared by the continuous evaluation and app stream.

Revised 2026-12-05 (phase10/ALERT_POLICY_PREREGISTRATION.md). Parameters were chosen on development
records only. LEGACY_AF reproduces the policy behind the first Phase 10 held-out report.
"""

from collections import deque

from .frontend import FS

PVC_GAP = 5 * FS
# A PVC cluster notifies at its first flag with at least this PVC probability, or at its second flag.
# Tuned on CNN development outputs. SVM probabilities use another scale, so the SVM keeps ungated alerts.
PVC_ALERT_PROB = {'cnn': 0.95, 'svm': 0.0}
# AFib starts after this many available AFib windows whose mean AFib probability reaches AF_CONFIRM_PROB.
AF_CONFIRM = 4
AF_CONFIRM_PROB = 0.7
# AFib ends after AF_CLEAR available non-AFib windows (60 s) or AF_HOLD unavailable windows (120 s).
AF_CLEAR = 12
AF_HOLD = 24
# af_hold=None: an unavailable window counts as a non-AFib window, as in the first Phase 10 report.
LEGACY_AF = {'af_confirm': 2, 'af_clear': 3, 'af_prob': 0.0, 'af_hold': None}


class Alerts:
    def __init__(self, af_confirm=AF_CONFIRM, af_clear=AF_CLEAR, af_prob=AF_CONFIRM_PROB, af_hold=AF_HOLD,
                 pvc_prob=PVC_ALERT_PROB['cnn']):
        self.af_confirm, self.af_clear, self.af_prob, self.af_hold = af_confirm, af_clear, af_prob, af_hold
        self.pvc_prob = pvc_prob
        self.af_probs = deque(maxlen=af_confirm)
        self.non_af_streak = 0
        self.unavailable_streak = 0
        self.af_active = False
        self.last_pvc = None
        self.pvc_count = 0
        self.pvc_alerted = False

    def pvc(self, sample, probability=1.0):
        """Return True when this PVC flag should raise a notification."""
        if self.last_pvc is None or sample - self.last_pvc > PVC_GAP:
            self.pvc_count, self.pvc_alerted = 0, False
        self.last_pvc = sample
        self.pvc_count += 1
        if self.pvc_alerted or (self.pvc_count == 1 and probability < self.pvc_prob):
            return False
        self.pvc_alerted = True
        return True

    def rhythm(self, label, probability=None, available=True):
        """label is NSR, AFib, Other or None; available is False when the window had no usable estimate."""
        if not available and self.af_hold is not None:
            self.unavailable_streak += 1
            if self.af_active and self.unavailable_streak >= self.af_hold:
                self.af_active = False
                self.af_probs.clear()
                return 'end'
            return None
        self.unavailable_streak = 0
        if available and label == 'AFib':
            self.af_probs.append(1.0 if probability is None else float(probability))
            self.non_af_streak = 0
            if (not self.af_active and len(self.af_probs) == self.af_confirm and
                    sum(self.af_probs) / self.af_confirm >= self.af_prob):
                self.af_active = True
                return 'start'
            return None
        self.af_probs.clear()
        self.non_af_streak += 1
        if self.af_active and self.non_af_streak >= self.af_clear:
            self.af_active = False
            return 'end'
        return None
