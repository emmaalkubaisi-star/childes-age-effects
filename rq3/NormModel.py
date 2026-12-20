# NormModel.py
"""An AI norm: the expected MLU and its SD at an age, learned from training samples by small neural networks."""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from common.Age import Age
from common.Sample import Sample
from rq3.NormNetwork import NormNetwork


class NormModel:
    """An AI norm for MLU, learned from training samples, to give a score = (MLU - mean) / SD. The same recipe makes
    two AIs: our AI, from pair C (the corpora that replicate; score A), and the KIDEVAL AI, from KIDEVAL's pooled
    database (KidevalDatabase; score K).

    How the norm is made:
    1. Versions of the network are tried (VERSIONS: hidden layers, units, training steps).
    2. Each version is checked by leaving one child out at a time (all of the child's samples together): trained on
       the other children, it gives the mean and SD for the left-out child's samples. This is done with RUNS random
       starts. The check reports each single network (the mean and SD of its numbers over the RUNS starts) and the
       average of the RUNS networks, which is what is used in the end.
    3. A straight regression line of MLU on age, with the SD of the samples around it, is checked in the same way.
    4. The version whose average of RUNS networks fits the left-out children best (the lowest NLL, see metrics())
       is chosen. RUNS networks of that version are trained on all training samples and saved; their average is
       our norm.
    5. The SD is calibrated on the left-out children. The SD factor is the one that makes the chosen version's SD
       fit the left-out children best (factor^2 = the average of ((MLU - mean) / SD)^2 over the left-out samples);
       our SD = the networks' SD x the factor.
    Each training sample counts once.

    The average of RUNS networks: the mean is the average of their means; the SD also takes in how much the networks
    disagree: SD^2 = the average of their SD^2 + the variance of their means.
    """

    # (name, hidden layers, units per layer, training steps); one step uses all training samples once.
    # Every combination of 1 or 2 hidden layers, 2, 4 or 8 units per layer and 250, 500 or 1000 steps.
    VERSIONS = (("A", 1, 2, 250), ("B", 1, 2, 500), ("C", 1, 2, 1000),
                ("D", 1, 4, 250), ("E", 1, 4, 500), ("F", 1, 4, 1000),
                ("G", 1, 8, 250), ("H", 1, 8, 500), ("I", 1, 8, 1000),
                ("J", 2, 2, 250), ("K", 2, 2, 500), ("L", 2, 2, 1000),
                ("M", 2, 4, 250), ("N", 2, 4, 500), ("O", 2, 4, 1000),
                ("P", 2, 8, 250), ("Q", 2, 8, 500), ("R", 2, 8, 1000))
    RUNS = 10                      # random starts per version, and networks in the final norm
    SEED = 1                       # the first random start (run r uses SEED + r), so a run can be repeated
    LEARNING_RATE = 0.01           # Adam
    HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)

    def __init__(self, samples: list[Sample], device: torch.device, label: str = "Our AI"):
        """Prepare the training samples: ages and MLU on a z scale, and the child of each sample.

        Args:
            samples: The training samples (each with an age and an MLU).
            device: Where the networks are trained (the GPU if there is one).
            label: The name of this AI in the console, e.g. 'Our AI' or 'KIDEVAL AI'.
        """
        self.label = label
        self.samples = samples
        self.device = device
        ages = np.array([s.age for s in samples], dtype=float)
        self.mlu = np.array([s.measures["MLU"] for s in samples], dtype=float)
        # the z scale, so the networks work with numbers near 0 (the results are given back in months and morphemes)
        self.scaling = (float(ages.mean()), float(ages.std()), float(self.mlu.mean()), float(self.mlu.std()))
        self.ages = ages
        self.children = sorted({s.child_id for s in samples})
        index = {c: i for i, c in enumerate(self.children)}
        self.child_of = np.array([index[s.child_id] for s in samples])
        self.x = torch.tensor(self.z_age(ages), dtype=torch.float32, device=device)
        self.y = torch.tensor((self.mlu - self.scaling[2]) / self.scaling[3], dtype=torch.float32, device=device)
        self.check: list[dict] = []          # one row per version and one for the line (check())
        self.chosen: tuple | None = None      # the chosen version (name, layers, units, steps)
        self.loco: dict = {}                  # version -> the average of RUNS networks on the left-out samples
        self.sd_factor = 1.0                  # the SD calibration (step 5 above)
        self.calibrated: list[float] = []     # the chosen version's check after the SD calibration
        self.final: NormNetwork | None = None
        self.loaded = False                   # True if the norm was read from the saved file instead of trained
        self.trained_on = ""                  # the device and PyTorch version the norm was trained with

    def z_age(self, ages: np.ndarray) -> np.ndarray:
        """Ages on the z scale of the training samples.

        Args:
            ages: Ages in months.

        Returns:
            (age - mean age) / SD of the ages.
        """
        return (ages - self.scaling[0]) / self.scaling[1]

    # ---- training ----
    def train(self, layers: int, units: int, steps: int, weights: torch.Tensor, seed: int) -> NormNetwork:
        """Train a batch of networks, each on its own samples.

        Loss of one network: the Gaussian negative log-likelihood (NLL) of its training samples, on the z scale:
        0.5 * ((MLU - mean) / SD)^2 + log SD, averaged over its samples. It is small when the mean is close to the
        MLUs and the SD is as wide as their real spread (not wider, not narrower).

        Args:
            layers: Hidden layers.
            units: Units per hidden layer.
            steps: Training steps (Adam; each step uses all of a network's samples).
            weights: Shape (networks, samples): 1 = the network trains on that sample, 0 = it does not.
            seed: The seed of the random start.

        Returns:
            The trained networks.
        """
        net = NormNetwork(len(weights), layers, units, torch.Generator().manual_seed(seed)).to(self.device)
        optimiser = torch.optim.Adam(net.parameters(), lr=self.LEARNING_RATE)
        counts = weights.sum(dim=1)
        for _ in range(steps):
            optimiser.zero_grad()
            mean, log_sd = net(self.x)
            nll = 0.5 * ((self.y - mean) * torch.exp(-log_sd)) ** 2 + log_sd
            loss = ((nll * weights).sum(dim=1) / counts).sum()     # the networks' losses are independent
            loss.backward()
            optimiser.step()
        return net

    def to_morphemes(self, mean_z: torch.Tensor, log_sd_z: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Turn a network's output on the z scale into MLU in morphemes.

        Args:
            mean_z: Means on the z scale.
            log_sd_z: Log SDs on the z scale.

        Returns:
            The means and the SDs in morphemes.
        """
        mlu_mean, mlu_sd = self.scaling[2], self.scaling[3]
        mean = mlu_mean + mlu_sd * mean_z.detach().cpu().numpy()
        sd = mlu_sd * np.exp(log_sd_z.detach().cpu().numpy())
        return mean, sd

    # ---- the check: leave one child out ----
    def check_version(self, name: str, layers: int, units: int, steps: int) -> dict:
        """Check one version by leaving one child out at a time, with RUNS random starts.

        For each random start, one network per child is trained on all the other children (all trained together),
        and each sample gets its mean and SD from the network that did not see its child.

        Args:
            name: The version's name.
            layers: Hidden layers.
            units: Units per hidden layer.
            steps: Training steps.

        Returns:
            The row of the check: the version, each run's (NLL, MAE, share within 1 SD), and the same for the
            average of the RUNS networks.
        """
        start = time.time()
        n_children = len(self.children)
        child = torch.tensor(self.child_of, device=self.device)
        weights = (child[None, :] != torch.arange(n_children, device=self.device)[:, None]).float()
        pick = (torch.tensor(self.child_of), torch.arange(len(self.samples)))   # each sample's left-out network
        means = np.zeros((self.RUNS, len(self.samples)))
        sds = np.zeros_like(means)
        for r in range(self.RUNS):
            net = self.train(layers, units, steps, weights, self.SEED + r)
            with torch.no_grad():
                mean_z, log_sd_z = net(self.x)
            mean, sd = self.to_morphemes(mean_z.cpu()[pick], log_sd_z.cpu()[pick])
            means[r], sds[r] = mean, sd
        single = [self.metrics(means[r], sds[r]) for r in range(self.RUNS)]
        self.loco[name] = self.combine(means, sds)
        average = self.metrics(*self.loco[name])
        return {"version": [name, layers, units, steps], "single": single, "average": average,
                "seconds": round(time.time() - start, 1)}

    def check_line(self) -> dict:
        """Check the straight regression line in the same way: one child left out at a time.

        Fitted on the other children: MLU = a + b * age (least squares), with SD = the SD of their samples around
        the line (divided by n - 2).

        Returns:
            The row of the check for the line (no random start, so one result).
        """
        mean = np.zeros(len(self.samples))
        sd = np.zeros(len(self.samples))
        for c in range(len(self.children)):
            train, left = self.child_of != c, self.child_of == c
            b, a = np.polyfit(self.ages[train], self.mlu[train], 1)
            residuals = self.mlu[train] - (a + b * self.ages[train])
            mean[left] = a + b * self.ages[left]
            sd[left] = math.sqrt((residuals ** 2).sum() / (train.sum() - 2))
        return {"version": ["line", 0, 0, 0], "single": [], "average": self.metrics(mean, sd), "seconds": 0.0}

    @classmethod
    def combine(cls, means: np.ndarray, sds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The average of several networks for each sample.

        Args:
            means: Shape (networks, samples).
            sds: Shape (networks, samples).

        Returns:
            The average mean, and the SD that takes in both the networks' SDs and how much their means disagree.
        """
        return means.mean(axis=0), np.sqrt((sds ** 2).mean(axis=0) + means.var(axis=0))

    def metrics(self, mean: np.ndarray, sd: np.ndarray) -> list[float]:
        """How well a norm fits the samples it gives a mean and SD for.

        Args:
            mean: The expected MLU for each sample.
            sd: The SD for each sample.

        Returns:
            [NLL, MAE, within]: NLL = the Gaussian negative log-likelihood per sample, in morphemes (lower is
            better; it judges the mean and the SD together); MAE = the average distance between MLU and the mean,
            in morphemes; within = the share of samples within 1 SD of the mean (about 0.68 if the SD is right).
        """
        distance = np.abs(self.mlu - mean)
        nll = np.log(sd) + 0.5 * (distance / sd) ** 2 + self.HALF_LOG_2PI
        return [float(nll.mean()), float(distance.mean()), float((distance <= sd).mean())]

    def run(self) -> None:
        """Check every version and the line, choose the best version and train the final norm on all samples."""
        self.check = [self.check_version(*v) for v in self.VERSIONS]
        self.check.append(self.check_line())
        networks = [row for row in self.check if row["single"]]
        best = min(networks, key=lambda row: row["average"][0])
        self.chosen = tuple(best["version"])
        name, layers, units, steps = self.chosen
        mean, sd = self.loco[name]
        self.sd_factor = float(np.sqrt((((self.mlu - mean) / sd) ** 2).mean()))
        self.calibrated = self.metrics(mean, sd * self.sd_factor)
        weights = torch.ones(self.RUNS, len(self.samples), device=self.device)
        self.final = self.train(layers, units, steps, weights, self.SEED)
        self.trained_on = f"{self.device_name()}; PyTorch {torch.__version__}"

    def device_name(self) -> str:
        """The device the networks are trained on, in words.

        Returns:
            The GPU's name, or 'CPU'.
        """
        return torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"

    # ---- the norm ----
    def predict(self, ages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Our norm at some ages: the average of the final networks.

        Args:
            ages: Ages in months.

        Returns:
            The expected MLU and its SD at each age, in morphemes (the SD calibrated, step 5 in the class notes).
        """
        x = torch.tensor(self.z_age(np.asarray(ages, dtype=float)), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            mean_z, log_sd_z = self.final(x)
        mean, sd = self.combine(*self.to_morphemes(mean_z, log_sd_z))
        return mean, sd * self.sd_factor

    def line(self, ages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The straight regression line of MLU on age, fitted on all training samples (the second check).

        Args:
            ages: Ages in months.

        Returns:
            The line's MLU at each age, and its SD (the SD of the samples around the line, divided by n - 2; the
            same at every age).
        """
        b, a = np.polyfit(self.ages, self.mlu, 1)
        sd = math.sqrt(((self.mlu - (a + b * self.ages)) ** 2).sum() / (len(self.samples) - 2))
        ages = np.asarray(ages, dtype=float)
        return a + b * ages, np.full(len(ages), sd)

    def score(self, mlu: float, age: float) -> float:
        """Score A: how many of our SDs the MLU is from our expected MLU at that age.

        Args:
            mlu: The sample's MLU (our count).
            age: The sample's age in months.

        Returns:
            (MLU - mean) / SD.
        """
        mean, sd = self.predict(np.array([age]))
        return float((mlu - mean[0]) / sd[0])

    # ---- saving, so the norm is not trained again when nothing changed ----
    def fingerprint(self) -> str:
        """A short code for the training samples, the settings and this code: if any of them changes, the saved norm
        is not used and the norm is trained again.

        Returns:
            A hexadecimal code.
        """
        code = b"".join(Path(f).read_bytes() for f in (__file__, Path(__file__).parent / "NormNetwork.py"))
        text = repr((self.VERSIONS, self.RUNS, self.SEED, self.LEARNING_RATE,
                     sorted((s.corpus, s.file, round(s.age, 4), round(s.measures["MLU"], 6)) for s in self.samples)))
        return hashlib.sha256(text.encode() + code).hexdigest()[:16]

    def save(self, path: Path) -> None:
        """Save the final networks, the chosen version, the scaling, the SD factor, the check and where it was trained.

        Args:
            path: The file, e.g. Results\\RQ3_model.pt.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"fingerprint": self.fingerprint(), "chosen": list(self.chosen), "scaling": list(self.scaling),
                    "sd_factor": self.sd_factor, "calibrated": self.calibrated, "check": self.check,
                    "trained_on": self.trained_on, "state": self.final.state_dict()}, path)

    def load(self, path: Path) -> bool:
        """Read the saved norm, if it was made from the same training samples, settings and code.

        Args:
            path: The file.

        Returns:
            True if the norm was read; False if there is no file, it was made from other samples, settings or code,
            or it cannot be read (then the norm is trained again and the file replaced).
        """
        if not path.is_file():
            return False
        try:
            saved = torch.load(path, map_location=self.device, weights_only=True)
            if saved.get("fingerprint") != self.fingerprint():
                return False
            _, layers, units, _ = saved["chosen"]
            final = NormNetwork(self.RUNS, layers, units, torch.Generator()).to(self.device)
            final.load_state_dict(saved["state"])
        except Exception:                       # any file that cannot be read as a saved norm: train again
            return False
        self.chosen = tuple(saved["chosen"])
        self.scaling = tuple(saved["scaling"])
        self.sd_factor = float(saved["sd_factor"])
        self.calibrated = saved["calibrated"]
        self.check = saved["check"]
        self.trained_on = saved["trained_on"]
        self.final = final
        self.loaded = True
        return True

    # ---- console ----
    def console_lines(self) -> list[str]:
        """The check and the chosen norm, to look at before the scores are made.

        Returns:
            The console lines.
        """
        out = [f"{self.label}, leave-one-child-out check ({len(self.children)} children, {len(self.samples)} samples; "
               f"{self.RUNS} random starts per version):",
               "  version (layers x units, steps)   single network: NLL, MAE, within 1 SD (mean ± SD "
               f"of the {self.RUNS})   |  average of {self.RUNS}: NLL, MAE, within 1 SD"]
        for row in self.check:
            name, layers, units, steps = row["version"]
            nll, mae, within = row["average"]
            if row["single"]:
                single = np.array(row["single"])
                m, s = single.mean(axis=0), single.std(axis=0, ddof=1)
                part = f"{m[0]:.3f} ± {s[0]:.3f}, {m[1]:.3f} ± {s[1]:.3f}, {m[2]:.3f} ± {s[2]:.3f}"
                out.append(f"  {name} ({layers} x {units}, {steps}):  {part}   |  {nll:.3f}, {mae:.3f}, "
                           f"{within:.3f}  ({row['seconds']} s)")
            else:
                out.append(f"  straight regression line:  {' ' * 36}|  {nll:.3f}, {mae:.3f}, {within:.3f}")
        name = self.chosen[0]
        nll, mae, within = self.calibrated
        out.append(f"Chosen: version {name} (the lowest NLL of the average of {self.RUNS})"
                   + ("; read from the saved file, not trained again" if self.loaded else ""))
        out.append(f"SD calibrated on the left-out children: x {self.sd_factor:.3f}; check after it: NLL {nll:.3f}, "
                   f"MAE {mae:.3f}, within 1 SD {within:.3f}")
        out.append(f"Trained on: {self.trained_on}")
        out.append(f"{self.label}'s norm (average of {self.RUNS} networks trained on all {len(self.samples)} samples, "
                   f"SD calibrated):")
        ages = np.array([21.0, 24.0, 27.0, 30.0, 33.0, 36.0])
        mean, sd = self.predict(ages)
        line_mean, line_sd = self.line(ages)
        for age, m, s, lm, ls in zip(ages, mean, sd, line_mean, line_sd):
            out.append(f"  {Age.fmt(age)}: mean {m:.3f}, SD {s:.3f}   (line: mean {lm:.3f}, SD {ls:.3f})")
        return out
