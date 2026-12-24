"""Pull immutable checkpoints from a Savant SSH run and verify each SHA256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import zipfile


from evaluation import RESULTS

STATUS = RESULTS / "remote_progress.json"


# Calculate SHA256 locally to check the downloaded weights
def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Preparing the SSH command for the selected training machine
def command(args, shell):
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-o", "ServerAliveInterval=15", "-o", "ConnectTimeout=40",
            "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={args.hosts}",
            "-i", str(args.key), "-p", str(args.port), args.host,
            "cd " + shlex.quote(args.project) + " && " + shell]


# Read the remote command output
def read(args, shell):
    return subprocess.check_output(command(args, shell), timeout=90).decode().strip()


# Download separate byte ranges of the same fixed checkpoint
def copy_ranges(args, remote, temp, size, offset):
    """Resume a single immutable file over several independent SSH channels."""
    width = (size - offset + args.channels - 1) // args.channels
    if width <= 0:
        return
    parts = [(start, min(width, size-start), temp.with_suffix(f".{start}.range"))
             for start in range(offset, size, width)]

    # Resume the unfinished part of a single range
    def transfer(part):
        start, count, path = part
        done = path.stat().st_size if path.exists() else 0
        attempts = 0
        while done < count and attempts < 12:
            shell = (f"dd if={shlex.quote(remote)} bs=1M iflag=skip_bytes,count_bytes "
                     f"skip={start+done} count={count-done} status=none")
            # A slow or reset connection must not hold up all the other ranges.
            with path.open("ab") as f, subprocess.Popen(command(args, shell), stdout=f) as ssh:
                mark = done
                while True:
                    try:
                        ssh.wait(timeout=75)
                        break
                    except subprocess.TimeoutExpired:
                        position = f.tell()
                        if position - mark < 1_000_000:
                            ssh.kill()
                            ssh.wait()
                            break
                        mark = position
            done = path.stat().st_size
            attempts += 1
            print(path.name, done, "/", count, flush=True)
            if done < count:
                time.sleep(3)
        if path.stat().st_size != count:
            raise ValueError("Short transfer")

    with ThreadPoolExecutor(max_workers=args.channels) as pool:
        list(pool.map(transfer, parts))
    with temp.open("ab") as f:
        for _, _, path in parts:
            with path.open("rb") as piece:
                shutil.copyfileobj(piece, f)
    for _, _, path in parts:
        path.unlink()


# Verify the downloaded file before keeping it as a checkpoint
def download(args, remote, name, archive=True):
    target = args.destination / name
    if target.exists():
        return
    temp = target.with_suffix(target.suffix + ".part")
    src = shlex.quote(remote)
    details = read(args, f"stat -c %s {src} && sha256sum {src}").split()
    size, digest = int(details[0]), details[1]
    if len(digest) != 64:
        raise ValueError("Missing remote hash")
    offset = temp.stat().st_size if temp.exists() else 0
    print("Copying", name, "from byte", offset, flush=True)
    if args.channels > 1 and size > 10_000_000:
        copy_ranges(args, remote, temp, size, offset)
    else:
        with temp.open("ab") as f:
            subprocess.run(command(args, f"tail -c +{offset+1} " + src), stdout=f,
                           timeout=1500, check=True)
    if checksum(temp) != digest:
        temp.rename(target.with_suffix(".bad-" + str(time.time_ns())))
        raise ValueError("SHA256 mismatch for " + name)
    if archive:
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None:
                raise ValueError("Corrupt download of " + name)
    temp.replace(target)
    target.with_suffix(target.suffix + ".sha256").write_text(digest + "  " + name + "\n")
    print("Verified", name, target.stat().st_size, digest, flush=True)


# Check for completed steps and back them up while training continues
def monitor(args):
    args.destination.mkdir(exist_ok=True, parents=True)
    STATUS.parent.mkdir(exist_ok=True)
    deadline = time.monotonic() + 60 * args.minutes
    while time.monotonic() < deadline:
        try:
            # Read only complete records. A process may be appending a new line.
            log = read(args, """{ cat model/weights/savant_base/metrics.jsonl
echo SFT
if test -f model/weights/savant_sft/metrics.jsonl; then cat model/weights/savant_sft/metrics.jsonl; fi
if grep -q 'Saved both stages in savant_results.zip' train.log; then echo COMPLETE; fi
}""")
            runs = {"savant_base": [], "savant_sft": []}
            stage = "savant_base"
            for line in log.splitlines():
                if line == "SFT":
                    stage = "savant_sft"
                if line.startswith('{"step":') and line.endswith("}"):
                    runs[stage].append(json.loads(line))
            runs = {k: v for k, v in runs.items() if v}
            if "savant_base" not in runs:
                raise ValueError("No pretraining metrics")
            tmp = STATUS.with_suffix(".part")
            tmp.write_text(json.dumps({"runs": runs, "updated": time.time()}))
            tmp.replace(STATUS)
            step = runs["savant_base"][-1]["step"]
            print(time.strftime("%H:%M:%S"), step, runs["savant_base"][-1]["tokens_sec"], flush=True)
            if log.endswith("COMPLETE"):
                download(args, "savant_results.zip", "savant_results.zip")
                download(args, "model/weights/savant_base/latest.pt", "pretrain-latest.pt")
                download(args, "train.log", "train.log", archive=False)
                return
            for n in sorted(args.snapshots, reverse=True):
                if n <= step:
                    name = f"latest-{n:06}.pt"
                    download(args, "model/weights/savant_base/" + name, name)
        except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
            print("Backup error", exc, flush=True)
            # The laptop may be offline for an extended period. Keep retrying
            # within the configured window and resume the same immutable file.
        time.sleep(args.interval)
    raise TimeoutError("Backup window ended before export")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--hosts", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--project", default="/workspace/SavantLLM")
    p.add_argument("--snapshots", nargs="*", type=int, default=[])
    p.add_argument("--minutes", type=int, required=True)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--channels", type=int, choices=range(1, 9), default=1)
    monitor(p.parse_args())
