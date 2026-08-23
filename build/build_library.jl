# build/build_library.jl — C shared library via PackageCompiler.

# ── MEMORY: THE BUILD COMPLETES, BUT NEEDS SWAP ──────────────────────
#
# RESOLVED 2026-08-21. It builds in 6m22s with the hardware-agnostic
# multiversioned cpu_target intact. What was needed:
#
#   * the core split (MTK / OrdinaryDiffEq / Plots -> extensions). Bundled
#     ARTIFACTS went from 608 MiB to 657 KiB. This was necessary and not
#     sufficient: the link step is dominated by LLVM, not by the manifest.
#   * a bigger swapfile. PackageCompiler says so itself --
#       "Free system memory dropped to 108.406 MiB during sysimage
#        compilation ... it may have been OOM-killed"
#     with ProcessSignaled(9). 4 GB of swap was not enough; ~24 GB on NVMe
#     plus vm.swappiness=100 is, and the working set is cold enough that
#     paging is tolerable.
#
# RE-VERIFIED 2026-08-23 against e5e57b2: exit 0 in 8m25s, 28 exported
# igc_ symbols matching igc.h exactly, and the C example agreeing with
# the Julia path to the bit. Build time varies with how much of the
# working set stays resident; it is swap I/O, not a regression.
#
# WHY NOT cpu_target = "native". The default multiversioned target compiles
# three architecture variants and is the memory spike; a single target
# would cut it roughly threefold. It is NOT used, because hardware-agnostic
# output is a requirement -- the emitted .so carries the clones
# (igc_advance and igc_advance.14 are separate variants). Trade build-time
# memory for portability, never the reverse.
#
# The old note follows, for the record; its verdict was drawn before the
# core split and was more confident than the evidence supported.
#
# ── SUPERSEDED: THIS BUILD DOES NOT COMPLETE ON A 7 GB MACHINE ───────
#
# Measured 2026-08-21, four attempts. Symptom: the process vanishes during
# the final link with NO log output at all -- the OOM killer does not let
# it flush, so an empty log is the signature, not a clue.
#
#   attempt 1  full deps          MTK segfaults in its own precompile.jl:3
#                                 (signal 11, 696M allocations). 608 MiB of
#                                 artifacts, incl. x264/libvorbis/xkbcommon
#                                 from Plots.
#   attempt 2  same               identical -- PackageCompiler resolves the
#                                 environment from Project.toml, NOT from
#                                 what the source imports. Trimming imports
#                                 alone changes nothing.
#   attempt 3  deps removed       segfault GONE. Dies silently at link.
#   attempt 4  + filter_stdlibs   dies silently at link. ~3 GB available,
#              + JULIA_NUM_THREADS=1   2 GB swap already consumed.
#
# The failure mode CHANGED between 2 and 3 (crash-with-stack-trace ->
# vanish-with-no-output). Only the first was diagnostic of the code. The
# second is a machine limit.
#
# The verdict above was wrong. It was never a hard machine limit: the
# core split plus enough swap builds it here, on this 7 GB machine, with
# multiversioning intact. A remote builder was the fallback, not the fix.

using PackageCompiler

const PKG_ROOT = dirname(@__DIR__)
const OUT_DIR  = joinpath(PKG_ROOT, "lib")

@info "Building C library" PKG_ROOT OUT_DIR
isdir(OUT_DIR) && rm(OUT_DIR; recursive = true)

# INCREMENTAL BY DEFAULT: builds against the existing sysimage, which is
# smaller and far cheaper to link. Set IGC_FULL_BUILD=1 for a fully
# standalone image when size matters less than isolation.
const FULL = get(ENV, "IGC_FULL_BUILD", "0") == "1"
@info "Build mode" incremental = !FULL

create_library(PKG_ROOT, OUT_DIR;
               lib_name = "insulinglucosecontrol",
               precompile_execution_file = joinpath(@__DIR__, "precompile_workload.jl"),
               incremental = !FULL,
               # FILTER_STDLIBS drops stdlibs the package never touches.
               # Smaller image and, more to the point here, a smaller LINK
               # step -- which is where this build dies on a 7 GB machine.
               # Off by default because it can drop a stdlib reached only
               # dynamically; IGC_FILTER_STDLIBS=1 to trade that risk for
               # feasibility.
               filter_stdlibs = get(ENV, "IGC_FILTER_STDLIBS", "0") == "1",
               force = true,
               header_files = [joinpath(@__DIR__, "igc.h")])

@info "Done" contents=readdir(OUT_DIR)
@info """
Next:
  C       cc -I$(OUT_DIR)/include -L$(OUT_DIR)/lib -linsulinglucosecontrol examples/c/igc_example.c
  MATLAB  see examples/matlab/igc_example.m (loadlibrary needs igc.h)
  Python  needs no library — see examples/python/igc_example.py (juliacall)
"""
