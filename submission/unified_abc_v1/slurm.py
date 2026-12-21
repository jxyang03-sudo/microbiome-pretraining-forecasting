"""The few questions put to the scheduler (Slurm 18.08)."""
import getpass
import subprocess
import time

PREFIX = "u1p"


def name(index, part):
    return f"{PREFIX}_{index:02d}_{part}"


def call(cmd):
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, universal_newlines=True, timeout=120).stdout


def live(call=call):
    """{job id: (index, part, state)} of this study's jobs in the queue. COMPLETING jobs have ended for this purpose."""
    out = {}
    for row in call(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%j|%T"]).splitlines():
        job, rest = row.split("|", 1)
        label, state = rest.rsplit("|", 1)
        bits = label.split("_")
        if len(bits) == 3 and bits[0] == PREFIX and bits[1].isdigit() and bits[2].isdigit() and state.strip() != "COMPLETING":
            out[job.strip()] = int(bits[1]), int(bits[2]), state.strip()
    return out


def accounted(label, since, call=call):
    """Job ids with this name in the accounting records since a time (seconds since the epoch)."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(since))
    rows = call(["sacct", "-X", "-n", "-P", "-u", getpass.getuser(), "--name", label, "-S", stamp, "-o", "jobid"]).split()
    return set(rows)


def end_time(job, call=call):
    """End of the running allocation as the scheduler states it (seconds since the epoch), or None."""
    try:
        text = call(["squeue", "-h", "-j", str(job), "-o", "%e"]).strip()
        return time.mktime(time.strptime(text, "%Y-%m-%dT%H:%M:%S"))
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def submit(cmd, call=call):
    job = call(cmd).strip().split(";")[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected answer of sbatch: {job!r}")
    return job
