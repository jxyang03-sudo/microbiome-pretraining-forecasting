"""Paired stopping rule (design v1.4, section 7). Serialisable; one instance per comparison x model x repeat."""
import math

RESET, ARM_FLAG, MIN_STEPS = 0.001, 0.01, 640
FIRST, LAST = 150, 300          # budget in passes before and after the single extension


class PairedStop:
    def __init__(self, s, base):
        base = [float(x) for x in base]
        if len(base) != 2 or not all(math.isfinite(x) and x > 0 for x in base):
            raise ValueError("Two finite positive baseline losses are required")
        if s < 1:
            raise ValueError("S must be positive")
        self.S, self.base = int(s), base
        self.covered_at = [None, None]
        self.history = []                       # [step, normalised loss arm 1, normalised loss arm 2]
        self.best = self.best_step = None
        self.arm_best = [None, None]            # [(normalised loss, step)] per arm, eligible points only
        self.anchor = self.anchor_step = None
        self.status, self.extended = "running", False

    @property
    def interval(self):
        return max(self.S, 64)

    @property
    def patience(self):
        return max(10 * self.S, MIN_STEPS)

    @property
    def cap(self):
        return (LAST if self.extended else FIRST) * self.S

    def check_feasible(self):
        """An eligible validation point must exist inside the first budget."""
        if max(MIN_STEPS, self.S) > FIRST * self.S:
            raise ValueError("The minimum training amount does not fit into the budget")

    def is_point(self, step):
        return step > 0 and (step % self.interval == 0 or step in (FIRST * self.S, LAST * self.S))

    def cover(self, arm, step):
        if self.covered_at[arm] is None:
            self.covered_at[arm] = step

    def eligible(self, step):
        return step >= MIN_STEPS and all(c is not None and c <= step for c in self.covered_at)

    def feed(self, step, losses):
        """Register one common validation point. Returns (status, new_joint_best, [new_arm_best, ...])."""
        if self.status != "running":
            raise ValueError("The comparison has already stopped")
        if not self.is_point(step) or (self.history and step <= self.history[-1][0]) or step > self.cap:
            raise ValueError("Unexpected validation step")
        x = [float(v) for v in losses]
        if len(x) != 2 or not all(math.isfinite(v) and v >= 0 for v in x):
            raise ValueError("Invalid validation losses")
        x = [v / b for v, b in zip(x, self.base)]
        self.history.append([step, *x])
        new, arms = False, [False, False]
        if self.eligible(step):
            score = sum(x) / 2
            if self.best is None or score < self.best:
                self.best, self.best_step, new = score, step, True
            for i, v in enumerate(x):
                if self.arm_best[i] is None or v < self.arm_best[i][0]:
                    self.arm_best[i], arms[i] = [v, step], True
            if self.anchor is None or score <= self.anchor - RESET:
                self.anchor, self.anchor_step = score, step
            if step - self.anchor_step >= self.patience:
                self.status = "stopped"
        if self.status == "running" and step == self.cap:
            if self.extended:
                self.status = "budget-truncated"
                if self.best is None:
                    raise ValueError("No eligible validation point inside the budget")
            else:
                self.extended = True
        return self.status, new, arms

    def arm_flags(self):
        """Per arm: still improving by >= 1% of baseline in the last patience window (None = undecidable)."""
        end = self.history[-1][0]
        out = []
        for i in (1, 2):
            old = [h[i] for h in self.history if h[0] <= end - self.patience]
            new = [h[i] for h in self.history if h[0] > end - self.patience]
            out.append(bool(min(old) - min(new) >= ARM_FLAG) if old and new else None)
        return out

    def gaps(self):
        """Normalised loss at the common step minus the arm's own best, per arm."""
        row = next(h for h in self.history if h[0] == self.best_step)
        return [row[i + 1] - self.arm_best[i][0] for i in (0, 1)]

    def state(self):
        return {k: v for k, v in vars(self).items()}

    @classmethod
    def restore(cls, state):
        out = cls(state["S"], state["base"])
        if set(state) != set(vars(out)):
            raise ValueError("Unexpected stopping state")
        vars(out).update(state)
        return out
