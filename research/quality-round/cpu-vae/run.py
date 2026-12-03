"""Run the installed original H3 video VAE in one isolated ModelArts CPU process."""

from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import fcntl
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import signal
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHECKPOINT = "minimax_h3_video_vae_int8_convrot.safetensors"
HEADER_SHA256 = "924832324df60052c8bca092f0e78d76fe82e9c6583d7fd1131c53e11876ff06"
GIB = 1024**3
MAX_RSS_GIB = 32
CPU_THREADS = 8
DEFAULT_DEPLOY = Path.home() / "work/minimax-h3-deployment"
BOOT = ("import json,sys;p=json.load(sys.stdin);n={'__name__':'private_boot','__file__':'/tmp/h3-quality-round-cpu/runner/run.py'};"
        "exec(compile(p['runner'],'cpu_vae_runner.py','exec'),n);print(json.dumps(n['remote'](p)))")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_identity(path):
    s = path.stat()
    return s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def model_path(deployment):
    choices = (deployment / "ComfyUI/models/vae", Path.home() / "work/obs-kd-huabei3/ComfyUI/models/vae",
               deployment / "models/vae", deployment / "shared_models/vae")
    path = next(folder / CHECKPOINT for folder in choices if (folder / CHECKPOINT).is_file())
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < size < 32 * 1024**2 or sha(stream.read(size)) != HEADER_SHA256:
            raise ValueError("The installed original H3 VAE header does not match the recorded checkpoint.")
    return path


def process_identity(deployment):
    snapshot = []
    for worker in range(1, 5):
        pid = (deployment / "runtime" / f"worker-{worker}.pid").read_text().strip()
        start_tick = (Path("/proc") / pid / "stat").read_text().rsplit(")", 1)[1].split()[19]
        snapshot.append((pid, start_tick))
    return snapshot


def memory_headroom():
    reported = {}
    for row in Path("/proc/meminfo").read_text().splitlines():
        if row.startswith("MemAvailable:"):
            reported["host_bytes"] = int(row.split()[1]) * 1024
            break
    paths = ((Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
             (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
              Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")))
    for limit, use in paths:
        if limit.is_file() and use.is_file() and limit.read_text().strip() != "max":
            reported["cgroup_bytes"] = int(limit.read_text()) - int(use.read_text())
            break
    return min(reported.values())


def private_environment(job):
    env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH") if name in os.environ}
    env.update({"HOME": str(job), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "CUDA_VISIBLE_DEVICES": "", "ASCEND_RT_VISIBLE_DEVICES": "",
                "NPU_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(CPU_THREADS), "MKL_NUM_THREADS": str(CPU_THREADS),
                "OPENBLAS_NUM_THREADS": str(CPU_THREADS), "NUMEXPR_NUM_THREADS": str(CPU_THREADS)})
    for name in ("XDG_CACHE_HOME", "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR", "TMPDIR"):
        path = job / "cache" / name.lower()
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    return env


def validate_spec(spec):
    if spec["operation"] not in ("bench", "encode", "decode"):
        raise ValueError("Unexpected CPU operation.")
    if not (1 <= spec["frames"] <= 158 and 64 <= spec["width"] <= 576 and 64 <= spec["height"] <= 384
            and spec["width"] % 16 == spec["height"] % 16 == 0 and 60 <= spec["timeout"] <= 9000
            and spec["matrix"] in ("native", "dequant")):
        raise ValueError("This input exceeds the isolated CPU envelope.")
    frames = spec["frames"]
    if spec["operation"] in ("encode", "bench") and frames != 1 and (frames < 5 or (frames - 5) % 17):
        raise ValueError("Stock H3 video encode expects 1 frame or 17*k+5 frames for an exact round trip.")


def remote(payload):
    deployment = DEFAULT_DEPLOY
    spec = payload["spec"]
    validate_spec(spec)
    content = base64.b64decode(payload["input"], validate=True)
    if not (len(content) <= 96 * 1024**2 and sha(content) == spec["input_sha256"]):
        raise ValueError("Input media are invalid or changed during transfer.")
    checkpoint = model_path(deployment)
    stock_identity = file_identity(checkpoint)
    key = sha(json.dumps(spec, sort_keys=True).encode() + payload["runner"].encode())[:24]
    jobs = Path.home() / "work/h3-quality-round-cpu"
    jobs.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (jobs / "one-process.lock").open("a") as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("An isolated CPU VAE task is already running.")
        job = jobs / key
        job.mkdir(exist_ok=True, mode=0o700)
        receipt = job / "receipt.json"
        output = job / {"bench": "hero.mp4", "encode": "code.latent", "decode": "hero.mp4"}[spec["operation"]]
        if receipt.is_file() and output.is_file():
            result = json.loads(receipt.read_text())
            if result["output_sha256"] != file_sha(output) or result["input_sha256"] != spec["input_sha256"]:
                raise RuntimeError("Archived CPU receipt or artifact changed.")
            return {"receipt": result | {"cache_hit": True}, "artifact": base64.b64encode(output.read_bytes()).decode()}
        before = memory_headroom()
        if before < 2 * MAX_RSS_GIB * GIB:
            raise RuntimeError("CPU VAE preflight needs at least 64 GiB observed headroom.")
        production = process_identity(deployment)
        for old in (receipt, job / "child-result.json", output):
            old.unlink(missing_ok=True)
        (job / "runner.py").write_text(payload["runner"])
        (job / "spec.json").write_text(json.dumps(spec | {"checkpoint": str(checkpoint), "comfy": str(deployment / "ComfyUI")}))
        (job / "input.bin").write_bytes(content)
        command = ["nice", "-n", "15", str(deployment / "venv/bin/python"), "-B", str(job / "runner.py"), "--child"]
        start = time.monotonic()
        limit = MAX_RSS_GIB * GIB
        wanted = resource.RLIMIT_AS
        parent_pid = os.getpid()
        affinity = set(sorted(os.sched_getaffinity(0))[-CPU_THREADS:])
        def bound_child():
            os.sched_setaffinity(0, affinity)
            resource.setrlimit(wanted, (3 * limit, 3 * limit))
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent_pid:
                os._exit(126)
        highest_rss = 0
        with (job / "child.log").open("w") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=job,
                                     env=private_environment(job), start_new_session=True,
                                     preexec_fn=bound_child)
            try:
                while child.poll() is None:
                    if time.monotonic() - start > spec["timeout"]:
                        raise TimeoutError("This private CPU task reached its time budget.")
                    status = Path(f"/proc/{child.pid}/status")
                    if status.is_file():
                        with contextlib.suppress(FileNotFoundError):
                            for row in status.read_text().splitlines():
                                if row.startswith("VmRSS:"):
                                    highest_rss = max(highest_rss, int(row.split()[1]) * 1024)
                    if highest_rss > limit or memory_headroom() < limit:
                        raise RuntimeError("CPU VAE process reached its RSS or shared-headroom guard.")
                    if process_identity(deployment) != production:
                        raise RuntimeError("Resident service identity changed during private CPU VAE.")
                    time.sleep(.8)
            finally:
                if child.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=5)
        if child.returncode != 0:
            lines = (job / "child.log").read_text(errors="replace").splitlines()
            raise RuntimeError(f"CPU VAE child exited {child.returncode}. " + " ".join(lines[-9:])[-2000:])
        if process_identity(deployment) != production or file_identity(checkpoint) != stock_identity:
            raise RuntimeError("Resident or original weight-file identity changed.")
        result = json.loads((job / "child-result.json").read_text()) | {
            "model": CHECKPOINT, "checkpoint_header_sha256": HEADER_SHA256, "checkpoint_disk_identity_unchanged": True,
            "runner_sha256": sha(payload["runner"].encode()),
            "resident_processes_unchanged": True, "production_weight_written": False, "worker_queue_submissions": 0,
            "provider": "ModelArts isolated CPU", "input_sha256": spec["input_sha256"], "output_sha256": file_sha(output),
            "headroom_before_gib": round(before / GIB, 3), "max_sampled_gib_rss": round(highest_rss / GIB, 3),
            "rss_guard_gib": MAX_RSS_GIB, "nice": 15, "seconds": round(time.monotonic() - start, 3),
        }
        receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return {"receipt": result | {"cache_hit": False}, "artifact": base64.b64encode(output.read_bytes()).decode()}


def cpu_child():
    job = Path.cwd()
    spec = json.loads((job / "spec.json").read_text())
    signal.alarm(spec["timeout"])
    for name in ("torch_npu", "torch_mlu", "torch_directml"):
        sys.modules[name] = None
    sys.path.insert(0, spec["comfy"])
    sys.argv = [sys.argv[0], "--cpu", "--cpu-vae", "--fp32-vae", "--disable-dynamic-vram", "--disable-xformers",
                "--disable-all-custom-nodes", "--use-pytorch-cross-attention"]
    import comfy.options
    comfy.options.enable_args_parsing()

    import torch
    from comfy import model_management, sd, utils
    from comfy.quant_ops import QuantizedTensor
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    cpu = torch.device("cpu")
    if model_management.get_torch_device() != cpu or getattr(torch, "npu", None) is not None:
        raise RuntimeError("CPU VAE child detected an accelerator.")
    width, height, frames = (spec[key] for key in ("width", "height", "frames"))
    route = spec["operation"]
    report = {"torch": torch.__version__, "device": "cpu", "compute_dtype": "float32", "threads": CPU_THREADS,
              "cpu_affinity_count": len(os.sched_getaffinity(0)),
              "matrix_mode": spec["matrix"], "input_size": [width, height], "requested_frames": frames}
    clock = time.monotonic()
    with torch.inference_mode():
        tensors, metadata = utils.load_torch_file(spec["checkpoint"], device=cpu, return_metadata=True)
        vae = sd.VAE(sd=tensors, metadata=metadata, device=cpu, dtype=torch.float32)
        vae.throw_exception_if_invalid()
        if type(vae.first_stage_model).__name__ != "MiniMaxH3VideoVAE" or vae.device != cpu:
            raise RuntimeError("Original H3 video VAE failed validation.")
        quantized = [module for module in vae.first_stage_model.modules()
                     if isinstance(getattr(module, "weight", None), QuantizedTensor)]
        if len(quantized) != 144:
            raise RuntimeError(f"Expected four quantized transformer linears per block, found {len(quantized)}.")
        if spec["matrix"] == "dequant":
            for module in quantized:
                module.weight = torch.nn.Parameter(module.weight.dequantize().float(), requires_grad=False)
                module.layout_type = None
        report.update(quantized_linears_in_source=len(quantized), load_seconds=round(time.monotonic()-clock, 3))
        if route in ("encode", "bench"):
            raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", "input.bin",
                                           "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=90)
            if len(raw) != frames * width * height * 3:
                raise ValueError("Decoded input frame count or picture dimensions differ from the declared clock.")
            rgb = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(frames, height, width, 3)
            clock = time.monotonic()
            latent = vae.encode(rgb.float().mul_(1.0 / 255))
            report["encode_seconds"] = round(time.monotonic() - clock, 3)
            (job / "encode-timing.json").write_text(json.dumps(report))
        else:
            holder = load_file("input.bin", device="cpu")
            if "latent_format_version_0" not in holder:
                raise ValueError("Expected original Comfy latent version zero.")
            latent = holder["latent_tensor"]
        shape = tuple(latent.shape)
        if (len(shape) != 5 or shape[:2] != (1, 24) or shape[-2:] != (height//16, width//16)
                or not bool(torch.isfinite(latent).all())):
            raise ValueError(f"Unexpected original VAE latent shape {shape}.")
        report["latent_shape"] = list(shape)
        if route in ("encode", "bench"):
            save_file({"latent_tensor": latent.float().contiguous(), "latent_format_version_0": torch.tensor([])},
                      "code.latent")
        if route in ("decode", "bench"):
            clock = time.monotonic()
            picture = vae.decode(latent.float())
            report["decode_seconds"] = round(time.monotonic() - clock, 3)
            if picture.ndim == 5 and picture.shape[0] == 1:
                picture = picture[0]
            if tuple(picture.shape[1:]) != (height, width, 3) or picture.shape[0] < frames:
                raise ValueError(f"Unexpected VAE reconstruction shape {tuple(picture.shape)}.")
            pixels = picture[:frames]
            if not bool(torch.isfinite(pixels).all()) or float(pixels.std()) <= .003:
                raise ValueError("CPU VAE returned a nonfinite or near-constant reconstruction.")
            report["decoded_shape"] = list(picture.shape)
            report["pixels_std"] = round(float(pixels.std()), 5)
            from comfy_api.latest import InputImpl, Types
            components = Types.VideoComponents(images=pixels, frame_rate=Fraction(24))
            video = InputImpl.VideoFromComponents(components, bit_depth=8)
            video.save_to("hero.mp4", format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    (job / "child-result.json").write_text(json.dumps(report))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("bench", "encode", "decode"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--matrix", choices=("native", "dequant"), default="native")
    args = parser.parse_args()
    source = args.source.read_bytes()
    frames = args.frames if args.frames is not None else (144 if args.operation == "decode" else 158)
    spec = {"operation": args.operation, "width": args.width, "height": args.height,
            "frames": frames, "timeout": args.timeout, "matrix": args.matrix, "input_sha256": sha(source)}
    validate_spec(spec)
    sys.path.insert(0, str(ROOT / "h3-live-studio"))
    from engine.modelarts import ssh_argv
    result = subprocess.run([*ssh_argv(), shlex.join(["python3", "-B", "-c", BOOT])],
                            input=json.dumps({"runner": Path(__file__).read_text(), "spec": spec,
                                              "input": base64.b64encode(source).decode()}).encode(),
                            capture_output=True, timeout=args.timeout + 30)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-3000:])
    answer = json.loads(result.stdout)
    receipt = answer["receipt"]
    artifact = base64.b64decode(answer["artifact"], validate=True)
    if receipt["input_sha256"] != spec["input_sha256"] or receipt["output_sha256"] != sha(artifact):
        raise ValueError("CPU VAE output transport hash mismatch.")
    args.out.mkdir(exist_ok=True, parents=True)
    destination = args.out / ("code.latent" if args.operation == "encode" else "hero.mp4")
    destination.write_bytes(artifact)
    (args.out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        cpu_child()
    else:
        cli()
