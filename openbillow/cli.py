# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line: `openbillow_bake.py bake <folder> [--resume] [--frame-end N]
[--device auto|managed|cpu|cuda:0] [--checkpoint-every 10] [--keep-checkpoints 1] [--break-lock]`;
other sub-commands: `estimate`, `devices`, `diagnostics`, `preview`.

Bake folder layout: bake.json + objects.npz in,
vdb/openbillow_####.vdb, state/state_####.npz, status.json, bake.log (and guide/####.npy
for guide parents) out;
bake.lock while running, CANCEL to ask a running bake to stop.
Exit codes: 0 done, 2 cancelled, 3 out of VRAM, 4 bad settings / stale / command-line usage error, 1 other.
"""
import argparse
import dataclasses
import glob
import json
import os
import re
import shutil
import signal
import socket
import sys
import time
import traceback
import zipfile

import numpy as np

from . import __version__, usd_io
from .bakefiles import FRAME_FILES, LOCK_NAME, LOCK_STALE_S, lock_age, read_lock
from .bakefiles import frames_in as _frames_in, pid_alive as _pid_alive

EXIT_DONE, EXIT_ERROR, EXIT_CANCELLED, EXIT_VRAM, EXIT_SETTINGS = 0, 1, 2, 3, 4
DISK_RESERVE = 1 << 30  # keep this much free on the cache drive; the bake pauses before it would go below
DISK_CHECK_AFTER = 3    # frames written in this run before the projection is trusted
BACKEND = "warp"  # the one place a second backend changes


class BakeError(Exception):
    def __init__(self, message, code=EXIT_ERROR):
        super().__init__(message)
        self.code = code


# ---- small file helpers ----------------------------------------------------


def _extra_grids(sol, settings):
    """Further float grids for a gas VDB: `fuel` and `soot` (DIFFUSION), `reaction` (fire with reaction_shell > 0)."""
    extra = {}
    if sol.diffusion:
        extra["fuel"] = lambda: sol.output(sol.fuel)
        extra["soot"] = lambda: sol.output(sol.soot)
    if sol.fire and getattr(settings, "reaction_shell", 0) > 0:
        extra["reaction"] = sol.output_reaction
    return extra or None

def _replace(src, dst, tries=40):
    """os.replace that waits out Windows sharing violations: Blender holds the loaded VDB and
    polls status.json, and Windows refuses to replace a file another process has open
    (PermissionError). Retries for about 8 s, then raises."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 if i < 10 else 0.25)


def _replace_write(path, write):
    """write(fh) into a hidden temp file next to path, then os.replace, so
    readers (and a killed bake) never see a partial file. A failed or interrupted write removes its temp file."""
    d, name = os.path.split(path)
    tmp = os.path.join(d, f".{name}.tmp")
    try:
        with open(tmp, "wb") as fh:
            write(fh)
        _replace(tmp, path)
    except BaseException:
        _remove(tmp)
        raise


def _remove_retry(path, tries=40):
    """os.remove with the same wait for Windows sharing violations as _replace (Blender may be reading the frame)."""
    for i in range(tries):
        try:
            os.remove(path)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 if i < 10 else 0.25)


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _write_json(path, doc):
    _replace_write(path, lambda fh: fh.write(json.dumps(doc, indent=1).encode()))


class Lock:
    """bake.lock = {"pid", "host"}. A lock from a dead pid on this host is taken over, and so is
    an empty or damaged one older than LOCK_STALE_S. A live one, or one from another host (its
    pid cannot be checked from here), refuses the bake. `break_foreign` (--break-lock) also takes
    a lock from another host and a damaged one of any age, never a live one on this host."""

    def __init__(self, path, break_foreign=False):
        self.path = path
        self.break_foreign = break_foreign
        self.held = False

    def acquire(self):
        me = {"pid": os.getpid(), "host": socket.gethostname()}
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                other = read_lock(self.path)
                if other is None:
                    if not self.break_foreign and lock_age(self.path) <= LOCK_STALE_S:
                        raise BakeError(f"bake.lock is empty or damaged ({self.path}); if no bake "
                                        "is running, wait a minute or pass --break-lock", EXIT_SETTINGS)
                else:
                    host, pid = other
                    locked = f"bake folder is locked by pid {pid} on {host} ({self.path})"
                    if host == me["host"] and _pid_alive(pid):
                        raise BakeError(locked, EXIT_SETTINGS)
                    if host != me["host"] and not self.break_foreign:
                        raise BakeError(f"{locked}; if no bake is running on {host}, "
                                        "delete bake.lock or pass --break-lock", EXIT_SETTINGS)
                _remove(self.path)  # stale, or the user said to break it
                continue
            self.held = True  # from here on release() removes it, even if the write below fails
            with os.fdopen(fd, "w") as fh:
                json.dump(me, fh)
            return
        raise BakeError(f"could not take the lock {self.path}")

    def release(self):
        if self.held:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
            self.held = False


class Log:
    """Messages go to stdout and are appended to bake.log."""

    def __init__(self, path):
        self.fh = open(path, "a", encoding="utf-8", errors="replace")

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        self.fh.write(line + "\n")
        self.fh.flush()
        try:  # a console that cannot encode the line must not stop the bake or hide its error
            print(line, flush=True)
        except (UnicodeError, OSError):
            pass

    def close(self):
        self.fh.close()


# ---- bake ------------------------------------------------------------------

class Bake:
    def __init__(self, folder, args):
        self.folder = folder
        self.args = args
        self.vdb_dir = os.path.join(folder, "vdb")
        self.state_dir = os.path.join(folder, "state")
        self.guide_dir = os.path.join(folder, "guide")  # only for guide parents
        self.status_path = os.path.join(folder, "status.json")
        self.cancel_path = os.path.join(folder, "CANCEL")
        self.lock_path = os.path.join(folder, LOCK_NAME)
        self.status = {"state": "running", "frame": None, "frame_start": None,
                       "frame_end": None, "last_vdb": None, "sec_per_frame": None,
                       "eta_s": None, "vram_peak_mb": 0, "settings_hash": None,
                       "disk_mb": None, "disk_total_mb": None, "disk_free_mb": None,
                       "pid": os.getpid(), "message": ""}

    def set_status(self, **kw):
        self.status.update(kw)
        try:
            _write_json(self.status_path, self.status)
        except PermissionError:  # Blender still has it open after the retries: status is informational
            pass

    def cancel_is_new(self):
        """True if CANCEL was made after this bake took its lock, i.e. it is meant for this bake.
        Compares two files in the bake folder, so a share's clock can't disagree with ours."""
        try:
            return os.path.getmtime(self.cancel_path) > os.path.getmtime(self.lock_path)
        except OSError:
            return False

    def interrupted(self):
        """Clean up after SIGINT/SIGTERM; returns the message saying where Resume continues."""
        for d in (self.vdb_dir, self.state_dir, self.guide_dir):
            for p in glob.glob(os.path.join(glob.escape(d), ".*")):  # half-written frame
                _remove(p)
        done = _frames_in(self.state_dir, "state_*.npz")
        return (f"interrupted; Resume continues from frame {max(done)}" if done
                else "interrupted before the first checkpoint; Resume starts from the first frame")

    def checkpoint(self, sol, hasher):
        st = sol.save_state()
        h = hasher.digest(upto_frame=sol.frame)  # what this state depends on, not later frames
        path = os.path.join(self.state_dir, f"state_{sol.frame:04d}.npz")
        _replace_write(path, lambda fh: np.savez(fh, settings_hash=np.array(h), frame_start=np.array(self.frame_start), **st))
        keep = max(1, self.args.keep_checkpoints)
        for f, p in sorted(_frames_in(self.state_dir, "state_*.npz").items())[:-keep]:
            _remove_retry(p)

    def find_checkpoint(self, hasher, legacy, frame_start, log=lambda m: None):
        """Newest checkpoint whose settings hash matches -> (frame, path), or None.
        `legacy`: the whole-file hash that checkpoints from 0.5.3 and earlier store.
        Raises if there are checkpoints but none match (settings changed)."""
        found = sorted(_frames_in(self.state_dir, "state_*.npz").items(), reverse=True)
        for f, p in found:
            try:
                with np.load(p) as z:
                    if "frame_start" in z.files:
                        ok = (str(z["settings_hash"]) == hasher.digest(upto_frame=int(z["frame"]))
                              and int(z["frame_start"]) == frame_start)
                    else:  # 0.5.3 and earlier: no start frame stored, so it must not be later than the checkpoint
                        ok = str(z["settings_hash"]) == legacy and int(z["frame"]) >= frame_start - 1
            except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError):
                log(f"checkpoint {os.path.basename(p)} is unreadable, skipped")
                continue
            if ok:
                return f, p
        if found:
            raise BakeError("settings changed since the checkpoints were written; "
                            "free the bake to re-bake", EXIT_SETTINGS)
        return None

    def run(self, log):
        from .bakefile import SettingsHasher, _legacy_hash, read_bake
        from .backend import get_backend
        from .guiding import guide_frame_path
        from .liquid import LiquidSolver
        from .solver import SimulationDiverged, SmokeSolver
        from .vdb_io import write_liquid_vdb, write_ply, write_vdb

        args = self.args
        try:
            settings, f0, f1 = read_bake(self.folder)
            hasher = SettingsHasher(self.folder)
            h = hasher.digest()
        except (OSError, KeyError, ValueError, TypeError, AttributeError, zipfile.BadZipFile) as e:
            raise BakeError(f"cannot read bake settings: {e}", EXIT_SETTINGS)
        if args.frame_end is not None:
            f1 = args.frame_end
        if f1 < f0:
            raise BakeError(f"frame_end {f1} < frame_start {f0}", EXIT_SETTINGS)
        film = is_film(settings)
        if not film and settings.use_guide and settings.guide_source == "DOMAIN":
            if not settings.guide_parent:
                raise BakeError("guide source DOMAIN needs a guide parent", EXIT_SETTINGS)
            parent = os.path.normpath(os.path.join(self.folder, settings.guide_parent))
            missing = [f for f in range(f0, f1 + 1) if not os.path.isfile(guide_frame_path(parent, f))]
            if missing:
                raise BakeError(f"guide parent {parent}: no guide frames {missing[0]}-{missing[-1]} "
                                f"({len(missing)} missing); bake the parent domain first", EXIT_SETTINGS)
            settings = dataclasses.replace(settings, guide_parent=parent)
        os.makedirs(self.vdb_dir, exist_ok=True)  # up front: NFS mkdir races
        os.makedirs(self.state_dir, exist_ok=True)
        if not film and settings.write_guide:
            os.makedirs(self.guide_dir, exist_ok=True)
        for sub in ("vdb", "state", "guide"):  # leftovers of an interrupted write
            d = glob.escape(os.path.join(self.folder, sub))
            for pat in (".*.tmp", ".particles_snd*.usdc"):
                for p in glob.glob(os.path.join(d, pat)):
                    _remove(p)
        cancel_now = self.cancel_is_new()  # an older CANCEL is left over from an old cancel
        _remove(self.cancel_path)
        self.frame_start = f0
        self.set_status(frame_start=f0, frame_end=f1, settings_hash=h, frame=f0 - 1)
        if cancel_now:  # before anything below touches the previous bake's output
            self.set_status(state="cancelled", eta_s=None, message="cancelled before the first frame")
            log("cancelled before the first frame")
            return EXIT_CANCELLED
        if film:
            return self.run_film(settings, f0, f1, hasher, log)

        start = self.find_checkpoint(hasher, _legacy_hash(self.folder), f0, log) if args.resume else None
        from . import estimate
        obs = settings.estimate_kwargs()
        if settings.use_guide and settings.guide_source == "DOMAIN" and settings.guide_parent:
            from .guiding import guide_frame_path
            try:  # the guide velocity grid has the parent's resolution
                obs["guide_cells"] = int(np.prod(np.load(guide_frame_path(settings.guide_parent, f0), mmap_mode="r").shape[:3]))
            except (OSError, ValueError):
                pass
        need = estimate.estimate_bytes(settings.size, settings.resolution_max, **obs)
        host = estimate.host_bytes(settings.size, settings.resolution_max, **obs)
        b = _pick_backend(args.device, need, log, managed=getattr(args, "managed", False), host=host)
        m0 = b.memory()
        base_used = m0.total - m0.free  # other processes (Blender, desktop) + our CUDA context
        mode = b.memory_mode
        self.set_status(device=b.device_name, device_mode=mode)
        log(f"OpenBillow {__version__}, device {b.device_name} ({mode}), frames {f0}-{f1}, "
            f"resolution_max {settings.resolution_max}")
        mem = b.memory()
        output = host if mode != "gpu" else 0  # frame output comes out of the same RAM as the grids
        free = max(0, mem.free - output)
        if mem.total and need > free:  # the context already exists here, so only grids are missing
            res = estimate.max_resolution_for(free / 2**20 + estimate.FIXED_MB, settings.size, **obs)
            what = {"cpu": "RAM", "managed": "VRAM + RAM"}.get(mode, "VRAM")
            raise BakeError(
                f"needs about {need / 2**20:.0f} MB of {what} but only {free / 2**20:.0f} MB "
                + (f"(after {output / 2**20:.0f} MB for writing frames) " if output else "")
                + f"are free on {b.device_name}; try resolution_max {res} or free memory",
                EXIT_VRAM)
        liquid = is_liquid(settings)
        snd = liquid and bool(settings.use_spray_particles or settings.use_foam_particles
                              or settings.use_bubble_particles)
        if snd and not usd_io.have_pxr():
            raise BakeError("secondary particles need the 'pxr' (USD) module, which Blender's "
                            "bundled Python has; run the bake with it", EXIT_SETTINGS)
        sol = (LiquidSolver if liquid else SmokeSolver)(b, settings, frame_start=f0)
        if not args.resume:  # fresh bake: drop old output, only once nothing can refuse to start
            for sub, pattern in FRAME_FILES:
                for p in _frames_in(os.path.join(self.folder, sub), pattern).values():
                    _remove_retry(p)
            _remove(os.path.join(self.vdb_dir, "particles_snd.usdc"))
        log(f"{'liquid' if liquid else 'gas'} grid {sol.shape}, dx {sol.dx:.5g} m"
            + (f", noise grid {sol.noise.shape}" if not liquid and sol.noise else ""))
        if start is not None:
            frame, path = start
            with np.load(path) as z:
                sol.load_state(z)
            log(f"resumed from checkpoint frame {frame}")
            last = os.path.join(self.vdb_dir, f"openbillow_{frame:04d}.vdb")
            self.set_status(frame=frame, last_vdb=os.path.relpath(last, self.folder)
                            if os.path.exists(last) else None)
        elif args.resume:
            log("no checkpoint, starting from frame_start")
        for sub, pattern in FRAME_FILES:
            if sub == "state":
                continue
            for f, p in _frames_in(os.path.join(self.folder, sub), pattern).items():
                if f > sol.frame:  # stale frames after the resume point
                    _remove_retry(p)

        # Test hook "N[,mode...]": the bake "runs out of VRAM" after frame N when its device mode
        # is listed (default gpu). For tests/test_flamenco_task.py only.
        hook = (os.environ.get("OPENBILLOW_TEST_OOM_FRAME") or "0").split(",")
        oom_at = int(hook[0]) if mode in (hook[1:] or ["gpu"]) else 0
        times = []
        visc_warned = False
        first_frame = sol.frame
        disk = _DiskWatch(self.folder, (self.vdb_dir, self.guide_dir))
        while sol.frame < f1:
            if os.path.exists(self.cancel_path):
                return self.cancel(sol, hasher, log)
            try:
                st = sol.step_frame()
            except SimulationDiverged as e:  # nothing of this frame is on disk yet
                done = _frames_in(self.state_dir, "state_*.npz")
                raise BakeError(f"The simulation became unstable in frame {e.frame}. "
                                + (f"The last good checkpoint is frame {max(done)}. " if done else "")
                                + "Bake again with more Max Substeps or a lower Speed.") from e
            path = os.path.join(self.vdb_dir, f"openbillow_{st.frame:04d}.vdb")
            tmp = os.path.join(self.vdb_dir, f".openbillow_{st.frame:04d}.vdb.tmp")
            tmp_usd = os.path.join(self.vdb_dir, f".particles_snd_{st.frame:04d}.usdc")
            stage = {}  # seconds per output stage, logged with the frame (CODE-LIQ-019)
            t_out = time.perf_counter()
            try:
                if liquid:
                    def surface():
                        t = time.perf_counter()
                        out = sol.surface()
                        stage["surface"] = time.perf_counter() - t
                        return out
                    write_liquid_vdb(tmp, lambda: b.to_numpy(sol.phi), lambda: b.to_numpy(sol.vel),
                                     sol.min_corner, sol.dx, band=sol.NARROW_BAND,
                                     surface=surface, mesh_scale=sol.mesh_scale,
                                     wall_layers=sol.mesh_wall_layers, vel_scale=sol.vel_scale,
                                     colour=sol.colour_grid if settings.use_colour else None)
                    stage["vdb"] = time.perf_counter() - t_out - stage.get("surface", 0.0)
                    if settings.output_particles:
                        t = time.perf_counter()
                        ply = os.path.join(self.vdb_dir, f"particles_{st.frame:04d}.ply")
                        _replace_write(ply, lambda fh: write_ply(fh, *sol.particles_world(),
                                                                 sol.particle_colours()))
                        stage["ply"] = time.perf_counter() - t
                else:
                    write_vdb(tmp, lambda: sol.output(sol.density), sol.output_temperature,
                              lambda: sol.output(sol.vel), sol.output_min_corner, sol.dx,
                              flame=(lambda: sol.output(sol.flame)) if sol.fire else None,
                              vel_scale=sol.vel_scale,
                              extra=_extra_grids(sol, settings),
                              noise=(lambda: b.to_numpy(sol.noise.density),
                                     (lambda: b.to_numpy(sol.noise.flame)) if sol.fire else None,
                                     sol.noise.upres) if sol.noise
                              else (sol.ink.fine_density, None, sol.ink.upres)
                              if getattr(sol, "ink", None) else None,
                              fine_extra={f"ink_{c}": (lambda c=c: sol.ink.fine_density(c))
                                          for c in range(1, sol.ink.colours)}
                              if getattr(sol, "ink", None) and sol.ink.colours > 1 else None)
                if snd:
                    usd = os.path.join(self.vdb_dir, f"particles_snd_{st.frame:04d}.usdc")
                    usd_io.write_frame(tmp_usd, st.frame, sol.secondary_world(),
                                       settings.sndparticle_width, settings.fps)
                    _replace(tmp_usd, usd)
                if settings.write_guide:  # MAC velocity for child domains
                    vel = sol.guide_velocity()
                    _replace_write(guide_frame_path(self.folder, st.frame), lambda fh: np.save(fh, vel))
                _replace(tmp, path)
            except BaseException:
                _remove(tmp)
                _remove(tmp_usd)
                raise
            disk.frame([path, os.path.join(self.vdb_dir, f"particles_{st.frame:04d}.ply"),
                        guide_frame_path(self.folder, st.frame)],
                       os.path.join(self.vdb_dir, f"particles_snd_{st.frame:04d}.usdc") if snd else None)
            if (st.frame - f0 + 1) % max(1, args.checkpoint_every) == 0 and st.frame < f1:
                t = time.perf_counter()
                self.checkpoint(sol, hasher)
                disk.checkpoint(os.path.join(self.state_dir, f"state_{st.frame:04d}.npz"))
                stage["checkpoint"] = time.perf_counter() - t
            t_out = time.perf_counter() - t_out
            if oom_at and st.frame >= oom_at:
                from .backend import BackendOutOfMemory
                raise BackendOutOfMemory(f"OPENBILLOW_TEST_OOM_FRAME={oom_at}: fake out of VRAM")
            times = (times + [st.seconds])[-10:]
            spf = sum(times) / len(times)
            mem = b.memory()
            # only what this bake added, plus the CUDA context the estimate counts as FIXED_MB
            used = (mem.total - mem.free - base_used) // 2**20 + estimate.FIXED_MB
            peak = max(self.status["vram_peak_mb"], used)
            more, total, free = disk.projection(f1 - st.frame)
            self.set_status(frame=st.frame, last_vdb=os.path.relpath(path, self.folder),
                            sec_per_frame=round(spf, 3), eta_s=round(spf * (f1 - st.frame), 1),
                            vram_peak_mb=peak, disk_mb=disk.used >> 20, disk_total_mb=total >> 20,
                            disk_free_mb=free >> 20)
            if (not args.no_disk_check and st.frame - first_frame >= DISK_CHECK_AFTER and st.frame < f1
                    and more > free - DISK_RESERVE):
                msg = (f"Paused after frame {st.frame}: the rest of the bake needs about "
                       f"{more / 2**30:.1f} GB but only {free / 2**30:.1f} GB is free on the cache drive. "
                       "Free some space (or lower the resolution or Max Particles), then Resume.")
                if (st.frame - f0 + 1) % max(1, args.checkpoint_every) != 0:
                    self.checkpoint(sol, hasher)
                self.set_status(state="cancelled", eta_s=None, message=msg)
                log(msg)
                return EXIT_CANCELLED
            log(f"frame {st.frame}: {st.substeps} substeps, pressure iters "
                f"{st.pressure_iters}, " + (f"guiding PD iters {st.guide_iters}, " if st.guide_iters else "")
                + (f"{st.particles} particles, " if liquid else "")
                + (f"islands removed {sol.islands_removed[1]} ({sol.islands_removed[0]} cells), "
                   if liquid and getattr(settings, "min_island_cells", 0) and sol.islands_removed[1] else "")
                + (f"air voids filled {sol.voids_filled[1]} ({sol.voids_filled[0]} mesh voxels), "
                   if liquid and getattr(settings, "max_air_void_cells", 0) and sol.voids_filled[1] else "")
                + (f"viscosity iters {st.viscosity_iters} (residual {st.viscosity_residual:.2e}), "
                   if liquid and st.viscosity_iters else "")
                + f"{st.seconds:.2f} s, output {t_out:.2f} s"
                + (" (" + ", ".join(f"{k} {v:.2f}" for k, v in stage.items()) + ")" if stage else ""))
            if liquid and st.viscosity_capped and not visc_warned:
                visc_warned = True
                log(f"warning: the viscosity solve stopped at its iteration limit on frame {st.frame} without "
                    f"reaching its tolerance (residual {st.viscosity_residual:.2e}). "
                    + ("Mantaflow's solver stops the same way; " if settings.quality != "HIGH"
                       or settings.viscosity_solver != "COUPLED" else "")
                    + "shown once per bake.")
        self.checkpoint(sol, hasher)
        message = ""
        silent = [n for n, hit in sorted(getattr(sol, "flow_emitted", {}).items()) if not hit]
        if silent:  # CODE-GAS-058: a source that never reached a cell must not pass as a good bake
            with open(os.path.join(self.folder, "bake.json"), encoding="utf-8") as fh:
                rows = json.load(fh).get("flows", [])
            names = [(rows[n].get("name") if n < len(rows) else "") or f"flow {n + 1}" for n in silent]
            message = (f"Nothing came from {', '.join(names)}: outside the domain, too thin for the grid, "
                       "or Surface and Volume Emission are both 0.")
            log(f"warning: {message}")
        if snd:  # every frame is on disk by now: a failure here must not fail the bake
            try:
                message = self.merge_secondary(settings, f0, f1, sol.frame > first_frame, log)
            except Exception as e:  # noqa: BLE001 - disk full, USD error, destination in use
                log(traceback.format_exc().rstrip())
                message = f"Frames are complete but particles_snd.usdc failed; Resume retries the merge. ({e})"
                log(f"warning: {message}")
            _remove(os.path.join(self.vdb_dir, ".particles_snd.usdc"))  # after the except: Windows locks open files
        self.set_status(state="done", eta_s=0, message=message)
        log("done")
        return EXIT_DONE

    def run_film(self, s, f0, f1, hasher, log):
        """Thin-film puddle bake (CODE-LIQ-032): frame f0 is the initial film, every later frame
        the state at its end; the same folder layout, status, checkpoints and cancel as the 3D
        solvers."""
        from . import estimate
        from .bakefile import _legacy_hash
        from .thin_film import ThinFilm, cell_size_check, out_layers, write_frame
        args = self.args
        start = self.find_checkpoint(hasher, _legacy_hash(self.folder), f0, log) if args.resume else None
        level, msg = cell_size_check(s)  # "error" was refused by read_bake
        nz = out_layers(s)
        need = estimate.film_bytes(s.shape)
        b = _pick_backend(args.device, need, log, managed=getattr(args, "managed", False),
                          host=estimate.film_host_bytes(s.shape, nz))
        m0 = b.memory()
        base_used = m0.total - m0.free
        mode = b.memory_mode
        self.set_status(device=b.device_name, device_mode=mode)
        log(f"OpenBillow {__version__}, device {b.device_name} ({mode}), frames {f0}-{f1}, "
            f"thin film {s.shape[0]}x{s.shape[1]}, dx {s.dx * 1e3:.3g} mm, {nz} output layers")
        if level == "warn":
            log(f"warning: {msg}")
        if m0.total and need > m0.free:
            what = {"cpu": "RAM", "managed": "VRAM + RAM"}.get(mode, "VRAM")
            raise BakeError(f"needs about {need / 2**20:.0f} MB of {what} but only "
                            f"{m0.free / 2**20:.0f} MB are free on {b.device_name}; "
                            "use larger floor cells or a smaller domain", EXIT_VRAM)
        tf = ThinFilm(b, s)
        if tf.mass0 is None:
            tf.set_height(np.zeros(s.shape))
        if not args.resume:
            for sub, pattern in FRAME_FILES:
                for p in _frames_in(os.path.join(self.folder, sub), pattern).values():
                    _remove_retry(p)
        if start is not None:
            frame, path = start
            with np.load(path) as z:
                tf.load_state(z)
            log(f"resumed from checkpoint frame {frame}")
        elif args.resume:
            log("no checkpoint, starting from frame_start")
        for f, p in _frames_in(self.vdb_dir, "openbillow_*.vdb").items():
            if f > tf.frame:  # stale frames after the resume point
                _remove_retry(p)
        disk = _DiskWatch(self.folder, (self.vdb_dir,))
        path = os.path.join(self.vdb_dir, f"openbillow_{tf.frame:04d}.vdb")
        if start is None:
            path = write_frame(tf, nz, self.vdb_dir, tf.frame)
            disk.frame([path])
        self.set_status(frame=tf.frame, last_vdb=os.path.relpath(path, self.folder)
                        if os.path.exists(path) else None)
        times, first = [], tf.frame
        while tf.frame < f1:
            if os.path.exists(self.cancel_path):
                return self.cancel(tf, hasher, log)
            t0 = time.perf_counter()
            steps0, iters0 = tf.steps, tf.iters
            tf.step_frame()
            sec = time.perf_counter() - t0
            t_out = time.perf_counter()
            path = write_frame(tf, nz, self.vdb_dir, tf.frame)
            disk.frame([path])
            if (tf.frame - f0 + 1) % max(1, args.checkpoint_every) == 0 and tf.frame < f1:
                self.checkpoint(tf, hasher)
                disk.checkpoint(os.path.join(self.state_dir, f"state_{tf.frame:04d}.npz"))
            t_out = time.perf_counter() - t_out
            times = (times + [sec + t_out])[-10:]
            spf = sum(times) / len(times)
            mem = b.memory()
            used = (mem.total - mem.free - base_used) // 2**20 + estimate.FIXED_MB
            more, total, free = disk.projection(f1 - tf.frame)
            self.set_status(frame=tf.frame, last_vdb=os.path.relpath(path, self.folder),
                            sec_per_frame=round(spf, 3), eta_s=round(spf * (f1 - tf.frame), 1),
                            vram_peak_mb=max(self.status["vram_peak_mb"], used), disk_mb=disk.used >> 20,
                            disk_total_mb=total >> 20, disk_free_mb=free >> 20)
            if (not args.no_disk_check and tf.frame - first >= DISK_CHECK_AFTER and tf.frame < f1
                    and more > free - DISK_RESERVE):
                msg = (f"Paused after frame {tf.frame}: the rest of the bake needs about "
                       f"{more / 2**30:.1f} GB but only {free / 2**30:.1f} GB is free on the cache drive. "
                       "Free some space, then Resume.")
                self.checkpoint(tf, hasher)
                self.set_status(state="cancelled", eta_s=None, message=msg)
                log(msg)
                return EXIT_CANCELLED
            n = tf.steps - steps0
            log(f"frame {tf.frame}: {n} steps, {(tf.iters - iters0) / max(n, 1):.1f} V-cycles per step, "
                f"liquid {tf.liquid_volume() * 1e6:.4g} cm^3, {sec:.2f} s, output {t_out:.2f} s")
        self.checkpoint(tf, hasher)
        self.set_status(state="done", eta_s=0, message="")
        log("done")
        return EXIT_DONE

    def merge_secondary(self, settings, f0, f1, baked, log):
        """Merge the per-frame secondary particle files into particles_snd.usdc. `baked`: this
        run wrote new frames. Returns a message for status.json ("" when all is well)."""
        frames = _frames_in(self.vdb_dir, "particles_snd_*.usdc")
        out = os.path.join(self.vdb_dir, "particles_snd.usdc")
        have = os.path.exists(out)
        if not frames:
            if not have:
                log("warning: no per-frame secondary particle files found, skipping the merge")
            else:
                log("secondary particles: particles_snd.usdc is up to date")
            return ""
        if not baked and have and os.path.getmtime(out) > max(map(os.path.getmtime, frames.values())):
            log("secondary particles: particles_snd.usdc is up to date")
            return ""
        per_frame_files = list(frames.values())
        missing = [f for f in range(f0, f1 + 1) if f not in frames]
        if missing and have:  # per-frame files dropped after an earlier merge: take those frames from it
            old = usd_io.frames_in(out)
            frames.update({f: out for f in missing if f in old})
            missing = [f for f in missing if f not in old]
        if missing:  # merging what is left would replace the full file with a part of it
            message = (f"Particles not merged: {len(missing)} frames are in neither the per-frame "
                       f"files nor particles_snd.usdc. Bake again from the start.")
            log(f"warning: {message}")
            return message
        types = [t for t in usd_io.TYPES if getattr(settings, f"use_{t}_particles")]
        tmp_usd = os.path.join(self.vdb_dir, ".particles_snd.usdc")
        _remove(tmp_usd)
        size = usd_io.merge_frames(tmp_usd, frames, types, settings.sndparticle_width, settings.fps)
        _replace(tmp_usd, out)
        per_frame = 0
        if self.args.snd_keep_frames:
            per_frame = sum(map(os.path.getsize, per_frame_files))
        else:  # the merged file has every frame now; a resume reads the old ones back from it
            for p in per_frame_files:
                _remove(p)
        log(f"secondary particles: {len(frames)} frames, {size / 2**20:.0f} MB in particles_snd.usdc, "
            f"{per_frame / 2**20:.0f} MB in per-frame files, {(size + per_frame) / 2**20:.0f} MB on disk")
        return ""

    def cancel(self, sol, hasher, log):
        if sol.frame >= sol.frame_start:
            self.checkpoint(sol, hasher)
        try:
            os.remove(self.cancel_path)
        except FileNotFoundError:
            pass
        self.set_status(state="cancelled", eta_s=None, message=f"cancelled after frame {sol.frame}")
        log(f"cancelled after frame {sol.frame}")
        return EXIT_CANCELLED


class _DiskWatch:
    """Bytes this run writes per frame, and the projection to the last frame. Frame sizes change
    smoothly, so the newest frame stands for the rest; growth (more particles) is caught as it
    happens. The secondary particle merge briefly needs a second copy of all per-frame files."""

    def __init__(self, folder, dirs=()):
        self.folder, self.last, self.snd_last, self.ckpt = folder, 0, 0, 0
        files = [os.path.join(d, n) for d in dirs if os.path.isdir(d) for n in os.listdir(d)]
        self.used = sum(map(self._size, files))  # frames kept from an earlier run (resume)
        self.snd = sum(self._size(p) for p in files if os.path.basename(p).startswith("particles_snd"))

    @staticmethod
    def _size(p):
        try:
            return os.path.getsize(p)
        except OSError:
            return 0

    def frame(self, paths, snd_path=None):
        snd = self._size(snd_path) if snd_path else 0
        self.last = sum(map(self._size, paths)) + snd
        self.used += self.last
        self.snd += snd
        self.snd_last = snd

    def checkpoint(self, path):
        self.ckpt = self._size(path)  # a new one is written before the old one goes

    def projection(self, remaining):
        """-> (bytes still needed at the peak, projected total on disk at the end, free bytes)."""
        more = remaining * self.last
        merge = self.snd + remaining * self.snd_last  # the merged file, while the per-frame files still exist
        free = shutil.disk_usage(self.folder).free
        return more + merge + self.ckpt, self.used + more, free


def _pick_backend(device, need, log, managed=False, host=0):
    """`auto` (or empty) follows estimate.device_plan: the GPU if the bake fits in free VRAM,
    else the GPU with managed memory paging through system RAM, else the CPU (slower, uses
    system RAM). When nothing fits it returns the option with the most room, so the caller's
    over-limit check names the largest resolution. `auto:cuda:1` picks the GPU to try. Any
    other value is passed to the backend as is. `managed` (or `managed:cuda:1`) forces CUDA
    managed memory: grids may exceed VRAM and page through system RAM (about 2x slower);
    the farm task reruns an out-of-VRAM bake this way. `managed=True` is the old test flag.
    `host`: system RAM frame output needs (estimate.host_bytes)."""
    from . import estimate
    from .backend import get_backend
    device = device or "auto"
    if device.startswith("managed"):
        device, managed = "auto" + device[7:], True
    if not device.startswith("auto"):
        return get_backend(BACKEND, device, managed=managed)
    gpu = device[5:] or "cuda"
    if managed:
        return get_backend(BACKEND, gpu, managed=True)
    try:
        b = get_backend(BACKEND, gpu)
    except Exception as e:  # noqa: BLE001 - no CUDA device or driver
        log(f"no usable GPU ({type(e).__name__}: {str(e)[:120]}); running on the CPU")
        return get_backend(BACKEND, "cpu")
    vram_free = b.memory().free
    ram_free = estimate.system_memory()[1]
    ok = estimate.managed_ok()
    plan = estimate.device_plan(need, vram_free, ram_free, ok, host)
    if plan == "none":  # does not fit anywhere: take the most room for the error message
        if ok:
            plan = "managed"
        elif ram_free > vram_free:
            plan = "cpu"
        else:
            plan = "gpu"
    if plan == "gpu":
        return b
    name = b.device_name
    del b  # drop the probe; a managed backend sets the allocator before its first array
    if plan == "managed":
        log(f"needs about {need / 2**20:.0f} MB, {vram_free / 2**20:.0f} MB of VRAM free on {name}: "
            f"paging through system RAM (about 2x slower)")
        return get_backend(BACKEND, gpu, managed=True)
    log(f"needs about {need / 2**20:.0f} MB but only {vram_free / 2**20:.0f} MB of VRAM are free on "
        f"{name}; running on the CPU (slower)")
    return get_backend(BACKEND, "cpu")


def _is_oom(e):
    from .backend import BackendOutOfMemory
    if isinstance(e, (MemoryError, BackendOutOfMemory)):
        return True
    s = str(e).lower()
    return any(k in s for k in ("out of memory", "cudaerrormemoryallocation", "failed to allocate"))


def _raise_interrupt(signum, frame):
    signal.signal(signum, signal.SIG_IGN)  # one is enough; a repeat must not break the cleanup
    raise KeyboardInterrupt


def cmd_bake(args):
    folder = os.path.abspath(args.folder)
    if not os.path.isfile(os.path.join(folder, "bake.json")):
        print(f"no bake.json in {folder}", file=sys.stderr)
        return EXIT_SETTINGS
    log = Log(os.path.join(folder, "bake.log"))
    bake = Bake(folder, args)
    lock = Lock(bake.lock_path, getattr(args, "break_lock", False))
    # Popen.terminate(), systemctl stop and farm workers send SIGTERM; end through the cleanup
    # below. On Windows terminate() can't be caught: the dead-pid takeover in Lock recovers.
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_interrupt)
    try:
        try:
            lock.acquire()
            return bake.run(log)
        except BakeError as e:
            code, msg = e.code, str(e)
        except KeyboardInterrupt:
            code, msg = EXIT_CANCELLED, bake.interrupted() if lock.held else "interrupted"
        except Exception as e:  # noqa: BLE001 — report everything through status.json
            code = EXIT_VRAM if _is_oom(e) else EXIT_ERROR
            msg = f"{type(e).__name__}: {e}"
            tb = traceback.format_exc().rstrip()
            if code == EXIT_VRAM:
                frame = (getattr(bake, "status", None) or {}).get("frame")
                msg = (f"Ran out of memory at frame {frame}. Lower the resolution or free "
                       f"memory; Resume continues from the last checkpoint. ({e})")
            if lock.held:  # status first: a logging failure must not hide the error from the panel
                bake.set_status(state="error", message=msg)
            log(tb)
        # A refused lock must not touch the running bake's status.json.
        if lock.held:
            bake.set_status(state="cancelled" if code == EXIT_CANCELLED else "error",
                            message=msg)
        log(msg if code == EXIT_CANCELLED else f"error: {msg}")
        return code
    finally:
        log.close()
        lock.release()


def is_film(settings):
    from .thin_film import FilmSettings
    return isinstance(settings, FilmSettings)


def is_liquid(settings):
    from .liquid import LiquidSettings
    return isinstance(settings, LiquidSettings)


def cmd_estimate(args):
    from . import estimate
    from .bakefile import read_bake
    try:
        settings, _, _ = read_bake(os.path.abspath(args.folder))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, zipfile.BadZipFile) as e:
        print(f"cannot read bake settings: {e}", file=sys.stderr)
        return EXIT_SETTINGS
    if is_film(settings):
        mb = estimate.film_total_mb(settings.shape)
        out = {"shape": list(settings.shape), "grid_mb": round(estimate.film_bytes(settings.shape) / 2**20, 1),
               "total_mb": round(mb, 1)}
        if args.limit_mb is not None:
            out.update(limit_mb=args.limit_mb, fits=mb <= args.limit_mb)
        print(json.dumps(out))
        return EXIT_DONE
    obs = settings.estimate_kwargs()
    res = args.resolution or settings.resolution_max
    out = {"resolution_max": res, "shape": list(estimate.grid_shape(settings.size, res, obs.get("dimensions", 3))),
           "grid_mb": round(estimate.estimate_bytes(settings.size, res, **obs) / 2**20, 1),
           "total_mb": round(estimate.estimate_total_mb(settings.size, res, **obs), 1)}
    if args.limit_mb is not None:
        out["limit_mb"] = args.limit_mb
        out["fits"] = out["total_mb"] <= args.limit_mb
        out["max_resolution"] = estimate.max_resolution_for(args.limit_mb, settings.size, **obs)
    print(json.dumps(out))
    return EXIT_DONE


def cmd_devices(args):
    from .backend import list_devices
    try:
        devs = list_devices(BACKEND)
    except ImportError:
        print(json.dumps({"warp_installed": False, "devices": []}))
        return EXIT_DONE
    print(json.dumps({"warp_installed": True, "devices": devs}))
    return EXIT_DONE


def cmd_preview(args):
    """Live preview server (openbillow/preview.py). The protocol owns the original stdout;
    fd 1 is pointed at stderr so Warp's and CUDA's own messages cannot corrupt it."""
    from .preview import serve
    out = os.fdopen(os.dup(1), "wb")
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        b = _pick_backend(args.device, 0, lambda m: print(m, file=sys.stderr))
    except Exception as e:  # noqa: BLE001
        out.write((json.dumps({"type": "error", "message": f"no device: {e}"}) + "\n").encode())
        out.flush()
        return EXIT_ERROR
    return serve(b, sys.stdin, out)


def cmd_diagnostics(args):
    """Warp/GPU facts for the support button (JSON). Never raises: failures become device_init_error."""
    import subprocess
    out = {"warp_version": None, "cuda_available": False, "device_init_error": None, "gpu_name": None,
           "compute_capability": None, "vram_total_mb": None, "vram_free_mb": None,
           "driver_version": None, "cuda_driver_version": None, "kernel_cache_exists": False,
           "kernel_cache_mb": None, "numpy_path": None, "warp_path": None}
    out["numpy_path"] = getattr(np, "__file__", None)
    try:
        from .backend import diagnostics
        out.update(diagnostics(BACKEND, args.device or ""))
    except Exception as e:  # the backend module could not be imported
        out["device_init_error"] = f"{type(e).__name__}: {e}"[:500]
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            out["driver_version"] = r.stdout.strip().splitlines()[0]
        if out["cuda_driver_version"] is None:
            m = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout)
            out["cuda_driver_version"] = m.group(1) if m else None
    except (OSError, subprocess.SubprocessError):
        pass
    print(json.dumps(out))
    return EXIT_DONE


class _Parser(argparse.ArgumentParser):
    """Usage errors exit with EXIT_SETTINGS; argparse's own 2 would read as "cancelled"."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(EXIT_SETTINGS, f"{self.prog}: error: {message}\n")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # python -I ignores PYTHONUTF8; the locale code page can fail
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    p = _Parser(prog="openbillow_bake.py", description="OpenBillow smoke bake")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    b = sub.add_parser("bake", help="bake a folder written by the add-on")
    b.add_argument("folder")
    b.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    b.add_argument("--frame-end", type=int, help="override frame_end from bake.json")
    b.add_argument("--device", help="auto (default: GPU, managed memory or the CPU, whichever fits), auto:cuda:1, "
                   "managed (GPU paging through system RAM, about 2x slower), managed:cuda:1, cpu, or cuda:0")
    b.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)  # force managed memory (tests)
    b.add_argument("--checkpoint-every", type=int, default=10, metavar="N")
    b.add_argument("--keep-checkpoints", type=int, default=1, metavar="N")
    b.add_argument("--no-disk-check", action="store_true",
                   help="do not pause when the projected output would not fit on the cache drive")
    b.add_argument("--snd-keep-frames", action="store_true",
                   help="keep the per-frame secondary particle files after a successful merge "
                        "(by default they are deleted: the merged file holds every frame)")
    b.add_argument("--snd-drop-frames", action="store_true", help=argparse.SUPPRESS)  # the default now
    b.add_argument("--break-lock", action="store_true",
                   help="take over a bake.lock left by another machine; only if no bake is running there")
    e = sub.add_parser("estimate", help="print the VRAM estimate for a bake folder (JSON)")
    e.add_argument("folder")
    e.add_argument("--resolution", type=int, help="override resolution_max")
    e.add_argument("--limit-mb", type=float, help="also report fits / largest resolution")
    sub.add_parser("devices", help="list CUDA devices with memory (JSON)")
    dg = sub.add_parser("diagnostics", help="GPU/Warp facts for support requests (JSON)")
    dg.add_argument("--device", default="")
    pv = sub.add_parser("preview", help="live preview server: JSON commands on stdin (see openbillow/preview.py)")
    pv.add_argument("--device", default="")
    args = p.parse_args(argv)
    return {"preview": cmd_preview, "bake": cmd_bake, "estimate": cmd_estimate, "devices": cmd_devices, "diagnostics": cmd_diagnostics}[args.cmd](args)
