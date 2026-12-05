"""Event policy shared by the continuous evaluation and app stream."""

from .frontend import FS

PVC_GAP = 5 * FS
AF_CONFIRM = 2
AF_CLEAR = 3


class Alerts:
    def __init__(self, af_confirm=AF_CONFIRM, af_clear=AF_CLEAR):
        self.af_confirm = af_confirm
        self.af_clear = af_clear
        self.af_streak = 0
        self.non_af_streak = 0
        self.af_active = False
        self.last_pvc = None

    def pvc(self, sample):
        new = self.last_pvc is None or sample - self.last_pvc > PVC_GAP
        self.last_pvc = sample
        return new

    def rhythm(self, label):
        is_af = label == 'AFib'
        self.af_streak = self.af_streak + 1 if is_af else 0
        self.non_af_streak = 0 if is_af else self.non_af_streak + 1
        if not self.af_active and self.af_streak >= self.af_confirm:
            self.af_active = True
            return 'start'
        if self.af_active and self.non_af_streak >= self.af_clear:
            self.af_active = False
            return 'end'
        return None
