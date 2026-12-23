#!/usr/bin/env python3
"""CHARTS Kotekan Pipeline Orchestrator.

Manages automated generation of Kotekan YAML configurations and execution of:
  - Tensor Core Correlator replay (cudaShuffleAstron + cudaCorrelatorAstron)
  - GPU Direct Beam Tracker replay (cudaAntennaMask + cudaDirectBeamTrackerCommand)
  - Native in-kotekan simulation (chartsFEngineSim)
Supports both PC (local desktop/workstation) and Cluster (Trillium / Slurm) environments.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .astro import resolve_beam_targets
from .constants import (
    CHARTS_LATITUDE_DEG,
    CHARTS_LONGITUDE_DEG,
    DEFAULT_SPACING_M,
)
from .presets import SimulationConfig, find_kotekan_binary

logger = logging.getLogger("kotekan.charts.sim.pipeline")


def parse_beam_targets(
    targets_str: Optional[str] = None,
    max_beams: int = 8,
    default_ra: float = 83.633,
    default_dec: float = 22.014,
    default_lst: float = 5.575,
    default_name: str = "Primary Target",
    obs_time: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Parses beam target definitions using astronomical catalog and dynamic visibility."""
    return resolve_beam_targets(
        targets_spec=targets_str,
        obs_time=obs_time or default_lst,
        max_beams=max_beams,
        lat_deg=CHARTS_LATITUDE_DEG,
        lon_deg=CHARTS_LONGITUDE_DEG,
    )


def create_correlator_yaml(
    yaml_path: Path,
    baseband_dir: Path,
    baseband_name: str,
    correlator_dir: Path,
    num_frames: int,
    num_elements: int = 64,
    num_local_freq: int = 336,
    samples_per_data_set: int = 1536,
    buffer_depth: int = 2,
    cpu_cores: Optional[List[int]] = None,
    cuda_device: int = 0,
) -> Path:
    """Generates Kotekan YAML for rawFileRead -> cudaProcess (correlator) -> rawFileWrite."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    correlator_dir.mkdir(parents=True, exist_ok=True)

    block_size = 2
    num_blocks = (num_elements // block_size) * (num_elements // block_size + 1) // 2
    elements_per_thread_block = 32
    cores = cpu_cores or [0, 1, 2, 3]
    cores_str = str(cores)

    content = f"""######################################################################
# CHARTS Replay & Astron Correlator Pipeline (cudaProcess)
# Source: {baseband_dir / baseband_name}_%07d.bin ({num_frames} frames)
######################################################################
type: config
log_level: info

cpu_affinity: {cores_str}

num_elements: {num_elements}
num_local_freq: {num_local_freq}
samples_per_data_set: {samples_per_data_set}
num_data_sets: 1
block_size: {block_size}
num_blocks: {num_blocks}
elements_per_thread_block: {elements_per_thread_block}
sizeof_int: 4
buffer_depth: {buffer_depth}

main_pool:
  kotekan_metadata_pool: chartsMetadata
  num_metadata_objects: 30

network_capture_buf:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: samples_per_data_set * num_local_freq * num_elements
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

host_correlation_buffer:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: num_local_freq * num_blocks * (block_size * block_size) * 2 * num_data_sets * sizeof_int
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

baseband_reader:
  kotekan_stage: rawFileRead
  buf: network_capture_buf
  base_dir: "{baseband_dir.as_posix()}"
  file_name: "{baseband_name}"
  file_ext: "bin"
  prefix_hostname: false
  end_interrupt: true

gpu:
  profiling: false
  kernel_path: "lib/cuda/kernels"
  commands: &command_list
    - name: cudaInputData
      in_buf: host_voltage
      gpu_mem: voltage
    - name: cudaSyncInput
    - name: cudaShuffleAstron
      gpu_mem_voltage: voltage
      gpu_mem_ordered_voltage: ordered_voltage
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      num_data_sets: 1
      block_size: {block_size}
      num_blocks: {num_blocks}
      buffer_depth: {buffer_depth}
    - name: cudaCorrelatorAstron
      gpu_mem_voltage: ordered_voltage
      gpu_mem_correlation_matrix: correlation_matrix
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      num_data_sets: 1
      block_size: {block_size}
      num_blocks: {num_blocks}
      elements_per_thread_block: {elements_per_thread_block}
      buffer_depth: {buffer_depth}
    - name: cudaSyncOutput
    - name: cudaOutputData
      in_buf: host_voltage
      gpu_mem: correlation_matrix
      out_buf: host_correlation
  gpu_{cuda_device}:
    kotekan_stage: cudaProcess
    gpu_id: {cuda_device}
    buffer_depth: {buffer_depth}
    commands: *command_list
    in_buffers:
      host_voltage: network_capture_buf
    out_buffers:
      host_correlation: host_correlation_buffer

correlator_dump:
  kotekan_stage: rawFileWrite
  in_buf: host_correlation_buffer
  base_dir: "{correlator_dir.as_posix()}"
  file_name: "corr"
  file_ext: "bin"
  num_frames_per_file: 1
  prefix_hostname: false
  skip_zero_frames: false
"""
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def create_beam_tracker_yaml(
    yaml_path: Path,
    baseband_dir: Path,
    baseband_name: str,
    tracker_dir: Path,
    tracker_name: str,
    num_frames: int,
    beam_targets: List[Dict[str, Any]],
    num_elements: int = 64,
    num_local_freq: int = 336,
    samples_per_data_set: int = 1536,
    max_beams: int = 8,
    integration_spectra: int = 320,
    buffer_depth: int = 2,
    cpu_cores: Optional[List[int]] = None,
    stage_type: str = "direct",
    enable_mask: bool = True,
    enable_bislc: bool = False,
    enable_transient_trigger: bool = False,
    cuda_device: int = 0,
    freq_start_hz: float = 300.0e6,
    freq_step_hz: float = 300.0e3,
    output_fp16: bool = False,
) -> Path:
    """Generates Kotekan YAML for rawFileRead -> cudaProcess (beam tracker) -> rawFileWrite."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    tracker_dir.mkdir(parents=True, exist_ok=True)

    cores = cpu_cores or [0, 1, 2, 3]
    cores_str = str(cores)
    initial_active_beams = len(beam_targets)

    # Format beam definitions depending on stage_type
    command_sections = []

    # 1. Input copy
    command_sections.append(
        """    - name: cudaInputData
      in_buf: host_voltage
      gpu_mem: voltage
    - name: cudaSyncInput"""
    )

    # 2. Antenna mask (optional)
    if enable_mask:
        command_sections.append(
            f"""    - name: cudaAntennaMaskCommand
      gpu_mem_voltage: voltage
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      buffer_depth: {buffer_depth}
      auto_detect_enabled: true"""
        )

    # 3. Direct Beam Tracker (cudaDirectBeamTrackerCommand)
    # Beam Tracker V5 is legacy and unsupported in CHARTS.
    if stage_type != "direct":
        raise ValueError(
            f"Unsupported stage_type='{stage_type}'. Beam Tracker V5 is legacy and unsupported; "
            "CHARTS exclusively uses the Direct Beam Tracker ('direct' / cudaDirectBeamTrackerCommand)."
        )

    target_lines = []
    for idx, t in enumerate(beam_targets):
        ra = t["ra_deg"]
        dec = t["dec_deg"]
        lst = t["lst_hours"]
        name = t.get("name", f"Beam {idx}")
        prefix = "" if idx == 0 else f"_{idx}"
        target_lines.append(f"      source_ra_deg{prefix}: {ra:.4f}  # Target: {name}")
        target_lines.append(f"      source_dec_deg{prefix}: {dec:.4f}")
        target_lines.append(f"      initial_lst_hours{prefix}: {lst:.4f}")
    targets_str = "\n".join(target_lines)

    command_sections.append(
        f"""    - name: cudaDirectBeamTrackerCommand
      gpu_mem_voltage: voltage
      gpu_mem_formed_beams: formed_beams
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      spacing_m: {DEFAULT_SPACING_M}
      max_beams: {max_beams}
      initial_active_beams: {initial_active_beams}
      buffer_depth: {buffer_depth}
      time_chunk_size: 256
      time_unroll: 4
      beam_tile_size: 4
      taper_type: "none"
      int4x2_real_high_nibble: false
      gain_weight_mode: "phase_only"
      output_fp16: {"true" if output_fp16 else "false"}
      site_lat_deg: {CHARTS_LATITUDE_DEG}
      site_lon_deg: {CHARTS_LONGITUDE_DEG}
      freq_start_hz: {freq_start_hz:.1f}
      freq_step_hz: {freq_step_hz:.1f}
{targets_str}"""
    )

    # 4. BiSLC (optional)
    if enable_bislc:
        command_sections.append(
            f"""    - name: cudaBiSLCCommand
      gpu_mem_formed_beams: formed_beams
      gpu_mem_cleaned_beams: formed_beams
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      spacing_m: {DEFAULT_SPACING_M}
      max_beams: {max_beams}
      initial_active_beams: {initial_active_beams}
      buffer_depth: {buffer_depth}
      diagonal_loading: 1.0e-4
      enabled: true
      freq_start_hz: {freq_start_hz:.1f}
      freq_step_hz: {freq_step_hz:.1f}"""
        )

    # 5. Transient trigger (optional)
    if enable_transient_trigger:
        cand_dir = (tracker_dir / "transients").as_posix()
        command_sections.append(
            f"""    - name: cudaTransientTriggerCommand
      gpu_mem_cleaned_beams: formed_beams
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      max_beams: {max_beams}
      buffer_depth: {buffer_depth}
      ring_buffer_depth: 16
      pre_trigger_frames: 4
      post_trigger_frames: 4
      sk_threshold: 0.08
      rfi_threshold: 0.30
      min_flagged_channels: 8
      dump_directory: "{cand_dir}"
      auto_dump_enabled: true
      enabled: true"""
        )

    # 6. Output transfer
    command_sections.append(
        """    - name: cudaSyncOutput
    - name: cudaOutputData
      in_buf: host_voltage
      gpu_mem: formed_beams
      out_buf: host_formed_beams"""
    )

    all_commands_str = "\n".join(command_sections)

    content = f"""######################################################################
# CHARTS Replay & Direct Beam Tracker Pipeline ({max_beams} Beams, cudaProcess)
# Source: {baseband_dir / baseband_name}_%07d.bin ({num_frames} frames)
######################################################################
type: config
log_level: info

cpu_affinity: {cores_str}

num_elements: {num_elements}
num_local_freq: {num_local_freq}
samples_per_data_set: {samples_per_data_set}
integration_spectra: {integration_spectra}
spacing_m: {DEFAULT_SPACING_M}
max_beams: {max_beams}
initial_active_beams: {initial_active_beams}
buffer_depth: {buffer_depth}
sizeof_complex_float: 8
sizeof_complex_half: 4

main_pool:
  kotekan_metadata_pool: chartsMetadata
  num_metadata_objects: 30

network_capture_buf:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: samples_per_data_set * num_local_freq * num_elements
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

host_formed_beams_buffer:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: samples_per_data_set * num_local_freq * max_beams * {"sizeof_complex_half" if output_fp16 else "sizeof_complex_float"}
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

baseband_reader:
  kotekan_stage: rawFileRead
  buf: network_capture_buf
  base_dir: "{baseband_dir.as_posix()}"
  file_name: "{baseband_name}"
  file_ext: "bin"
  prefix_hostname: false
  end_interrupt: true

gpu:
  profiling: false
  kernel_path: "lib/cuda/kernels"
  commands: &command_list
{all_commands_str}
  gpu_{cuda_device}:
    kotekan_stage: cudaProcess
    gpu_id: {cuda_device}
    buffer_depth: {buffer_depth}
    commands: *command_list
    in_buffers:
      host_voltage: network_capture_buf
    out_buffers:
      host_formed_beams: host_formed_beams_buffer

tracker_dump:
  kotekan_stage: rawFileWrite
  in_buf: host_formed_beams_buffer
  base_dir: "{tracker_dir.as_posix()}"
  file_name: "{tracker_name}"
  file_ext: "bin"
  num_frames_per_file: 1
  prefix_hostname: false
  skip_zero_frames: false
"""
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def create_accumulate_yaml(
    yaml_path: Path,
    baseband_dir: Path,
    baseband_name: str,
    output_dir: Path,
    num_frames: int,
    num_elements: int = 64,
    num_local_freq: int = 336,
    samples_per_data_set: int = 1536,
    num_frames_to_accumulate: int = 10,
    buffer_depth: int = 2,
    cpu_cores: Optional[List[int]] = None,
    cuda_device: int = 0,
) -> Path:
    """Generates Kotekan YAML for rawFileRead -> correlator cudaProcess -> chartsAccumulate -> rawFileWrite."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    block_size = 2
    num_blocks = (num_elements // block_size) * (num_elements // block_size + 1) // 2
    elements_per_thread_block = 32
    cores = cpu_cores or [0, 1, 2, 3]
    cores_str = str(cores)

    content = f"""######################################################################
# CHARTS Replay & Astron Correlator Pipeline with chartsAccumulate
# Source: {baseband_dir / baseband_name}_%07d.bin ({num_frames} frames)
######################################################################
type: config
log_level: info

cpu_affinity: {cores_str}

num_elements: {num_elements}
num_local_freq: {num_local_freq}
samples_per_data_set: {samples_per_data_set}
num_data_sets: 1
block_size: {block_size}
num_blocks: {num_blocks}
elements_per_thread_block: {elements_per_thread_block}
sizeof_int: 4
buffer_depth: {buffer_depth}

main_pool:
  kotekan_metadata_pool: chartsMetadata
  num_metadata_objects: 30

network_capture_buf:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: samples_per_data_set * num_local_freq * num_elements
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

host_correlation_buffer:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: num_local_freq * num_blocks * (block_size * block_size) * 2 * num_data_sets * sizeof_int
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

integrated_correlation_buffer:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: num_local_freq * num_blocks * (block_size * block_size) * 2 * num_data_sets * sizeof_int
  numa_node: 0
  metadata_pool: main_pool
  zero_new_frames: true
  mlock_frames: false

baseband_reader:
  kotekan_stage: rawFileRead
  buf: network_capture_buf
  base_dir: "{baseband_dir.as_posix()}"
  file_name: "{baseband_name}"
  file_ext: "bin"
  prefix_hostname: false
  end_interrupt: true

gpu:
  profiling: false
  kernel_path: "lib/cuda/kernels"
  commands: &command_list
    - name: cudaInputData
      in_buf: host_voltage
      gpu_mem: voltage
    - name: cudaSyncInput
    - name: cudaShuffleAstron
      gpu_mem_voltage: voltage
      gpu_mem_ordered_voltage: ordered_voltage
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      num_data_sets: 1
      block_size: {block_size}
      num_blocks: {num_blocks}
      buffer_depth: {buffer_depth}
    - name: cudaCorrelatorAstron
      gpu_mem_voltage: ordered_voltage
      gpu_mem_correlation_matrix: correlation_matrix
      num_elements: {num_elements}
      num_local_freq: {num_local_freq}
      samples_per_data_set: {samples_per_data_set}
      num_data_sets: 1
      block_size: {block_size}
      num_blocks: {num_blocks}
      elements_per_thread_block: {elements_per_thread_block}
      buffer_depth: {buffer_depth}
    - name: cudaSyncOutput
    - name: cudaOutputData
      in_buf: host_voltage
      gpu_mem: correlation_matrix
      out_buf: host_correlation
  gpu_{cuda_device}:
    kotekan_stage: cudaProcess
    gpu_id: {cuda_device}
    buffer_depth: {buffer_depth}
    commands: *command_list
    in_buffers:
      host_voltage: network_capture_buf
    out_buffers:
      host_correlation: host_correlation_buffer

charts_accumulate:
  kotekan_stage: chartsAccumulate
  in_buf: host_correlation_buffer
  out_buf: integrated_correlation_buffer
  num_frames_to_accumulate: {num_frames_to_accumulate}

accumulate_dump:
  kotekan_stage: rawFileWrite
  in_buf: integrated_correlation_buffer
  base_dir: "{output_dir.as_posix()}"
  file_name: "corr_accum"
  file_ext: "bin"
  num_frames_per_file: 1
  prefix_hostname: false
  skip_zero_frames: false
"""
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def create_beamformer_yaml(
    yaml_path: Path,
    baseband_dir: Path,
    baseband_name: str,
    output_dir: Path,
    output_name: str,
    num_frames: int,
    num_elements: int = 64,
    num_beams: int = 128,
    samples_per_data_set: int = 15360,
    integration_spectra: int = 10,
    input_mode: str = "fine",
    output_format: str = "int8",
    shard_id: int = 0,
    buffer_depth: int = 3,
    spacing_m: float = DEFAULT_SPACING_M,
    beam_l_step: Optional[float] = None,
    weights_file: Optional[Path] = None,
    output_beam_groups: Optional[Sequence[int]] = None,
    upchan_gain: Optional[Sequence[float]] = None,
    fine_output: bool = False,
    reference_upchan: bool = False,
) -> Path:
    """Generates Kotekan YAML for rawFileRead -> cudaChartsBeamformerCommand -> rawFileWrite.

    The beamformer always upchannelizes (U=32, K=10) and forms num_beams = 128 or 256 beams;
    input_mode is kept for callers but only accepts "fine". output_beam_groups
    (int8 only) writes those 16-beam groups and sizes the intensity frames for 16*G beams;
    the int8 parameter buffer, when a caller adds one, needs G beam tiles.

    Test-only options, never for production configs:
    upchan_gain (32 values) is set at the cudaProcess scope so that the beamformer and the
    reference command read the same values (upchan_gain_source: analytic unless all unity).
    fine_output writes the beamformer's fp16 fine voltages (gpu_mem_fine/out_buf_fine) to
    fine.shard{N}; reference_upchan adds cudaChartsReferenceUpchannelizer on the same raw
    voltage array and writes its float32 Re/Im planes to fine_ref_re/fine_ref_im.shard{N}.
    """
    if input_mode != "fine":
        raise ValueError("input_mode: coarse was removed; the beamformer is always fine (U=32)")
    if beam_l_step is None:  # the command's default: l spans [-0.64, 0.64) at B = 128 and 256
        beam_l_step = 0.01 * 128 / num_beams
    if num_beams not in (128, 256) or integration_spectra != 10:
        raise ValueError("the CHARTS beamformer requires num_beams 128 or 256 and "
                         "integration_spectra=10")
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_time_bf = samples_per_data_set // 32
    n_freq_out = 336 * 32

    n_time_out = (n_time_bf + integration_spectra - 1) // integration_spectra
    bytes_per_sample = 1 if output_format == "int8" else 4
    written_beams = num_beams if output_beam_groups is None else 16 * len(output_beam_groups)
    output_frame_bytes = n_time_out * n_freq_out * written_beams * bytes_per_sample
    weights_line = f'      weights_file: "{weights_file.as_posix()}"\n' if weights_file else ""
    if output_beam_groups is not None:
        groups = ", ".join(str(int(g)) for g in output_beam_groups)
        weights_line += f"      output_beam_groups: [{groups}]\n"

    gain_lines = ""
    if upchan_gain is not None:
        gains = [float(g) for g in upchan_gain]
        if len(gains) != 32:
            raise ValueError("upchan_gain needs 32 values")
        source = "unity" if all(g == 1.0 for g in gains) else "analytic"
        gain_lines = (f"  upchan_gain: [{', '.join(repr(g) for g in gains)}]\n"
                      f"  upchan_gain_source: {source}\n")
    fine_bytes = n_time_bf * n_freq_out * num_elements * 4      # half2 / float32 plane
    extra_buffers = extra_out = extra_bf_keys = extra_cmds = extra_copies = extra_writers = ""

    def host_buffer(name: str) -> str:
        return (f"\n{name}:\n  kotekan_buffer: standard\n  num_frames: buffer_depth\n"
                f"  frame_size: {fine_bytes}\n  numa_node: 0\n  mlock_frames: false\n"
                f"  use_hugepages: false\n  metadata_pool: main_pool\n")

    def copy_out(gpu_mem: str, out: str) -> str:
        return (f"    - name: cudaOutputData\n      in_buf: raw\n      gpu_mem: {gpu_mem}\n"
                f"      out_buf: {out}\n")

    def writer(stage: str, buf: str, file_name: str) -> str:
        return (f"\n{stage}:\n  kotekan_stage: rawFileWrite\n  in_buf: {buf}\n"
                f"  base_dir: \"{output_dir.as_posix()}\"\n  file_name: \"{file_name}\"\n"
                f"  file_ext: bin\n  prefix_hostname: false\n  num_frames_per_file: 1\n"
                f"  exit_after_n_files: {num_frames}\n")

    if fine_output:
        extra_buffers += host_buffer("fine_buf")
        extra_out += "    fine: fine_buf\n"
        extra_bf_keys += (f"      gpu_mem_fine: charts.fine.shard{shard_id}\n"
                          f"      out_buf_fine: fine\n")
        extra_copies += copy_out(f"charts.fine.shard{shard_id}", "fine")
        extra_writers += writer("write_fine", "fine_buf", f"fine.shard{shard_id}")
    if reference_upchan:
        extra_buffers += host_buffer("fine_ref_re_buf") + host_buffer("fine_ref_im_buf")
        extra_out += "    fine_ref_re: fine_ref_re_buf\n    fine_ref_im: fine_ref_im_buf\n"
        extra_cmds += (
            f"    - name: cudaChartsReferenceUpchannelizer\n"
            f"      in_buf: raw\n"
            f"      gpu_mem_voltage: charts.voltage.shard{shard_id}\n"
            f"      gpu_mem_fine_reference_real: charts.fine_ref_re.shard{shard_id}\n"
            f"      gpu_mem_fine_reference_imag: charts.fine_ref_im.shard{shard_id}\n"
            f"      out_buf_real: fine_ref_re\n"
            f"      out_buf_imag: fine_ref_im\n")
        extra_copies += (copy_out(f"charts.fine_ref_re.shard{shard_id}", "fine_ref_re")
                         + copy_out(f"charts.fine_ref_im.shard{shard_id}", "fine_ref_im"))
        extra_writers += (writer("write_fine_ref_re", "fine_ref_re_buf",
                                 f"fine_ref_re.shard{shard_id}")
                          + writer("write_fine_ref_im", "fine_ref_im_buf",
                                   f"fine_ref_im.shard{shard_id}"))

    content = f"""######################################################################
# CHARTS Unified GPU Intensity Beamformer Replay Pipeline ({input_mode}, {num_beams} Beams)
######################################################################
type: config
log_level: info
cpu_affinity: []
num_elements: {num_elements}
num_beams: {num_beams}
samples_per_data_set: {samples_per_data_set}
integration_spectra: {integration_spectra}
buffer_depth: {buffer_depth}
profiling: false

main_pool:
  kotekan_metadata_pool: chartsMetadata
  num_metadata_objects: 32

voltage_buf:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: samples_per_data_set * 336 * num_elements
  numa_node: 0
  mlock_frames: false
  use_hugepages: false
  metadata_pool: main_pool

intensity_buf:
  kotekan_buffer: standard
  num_frames: buffer_depth
  frame_size: {output_frame_bytes}
  numa_node: 0
  mlock_frames: false
  use_hugepages: false
  metadata_pool: main_pool
{extra_buffers}
read_voltage:
  kotekan_stage: rawFileRead
  buf: voltage_buf
  base_dir: "{baseband_dir.as_posix()}"
  file_name: "{baseband_name}"
  file_ext: bin
  prefix_hostname: false
  end_interrupt: false

gpu_beamformer:
  kotekan_stage: cudaProcess
  gpu_id: 0
  buffer_depth: {buffer_depth}
{gain_lines}  in_buffers:
    raw: voltage_buf
  out_buffers:
    intensity: intensity_buf
{extra_out}  commands:
    - name: cudaInputData
      in_buf: raw
      gpu_mem: charts.voltage.shard{shard_id}
    - name: cudaSyncInput
    - name: cudaChartsBeamformerCommand
      input_mode: {input_mode}
      output_format: {output_format}
      in_buf: raw
      out_buf: intensity
      shard_id: {shard_id}
      spacing_m: {spacing_m}
      beam_l_step: {beam_l_step}
{weights_line}      gpu_mem_voltage: charts.voltage.shard{shard_id}
      gpu_mem_intensity: charts.intensity.shard{shard_id}
{extra_bf_keys}{extra_cmds}    - name: cudaSyncOutput
    - name: cudaOutputData
      in_buf: raw
      gpu_mem: charts.intensity.shard{shard_id}
      out_buf: intensity
{extra_copies}
write_intensity:
  kotekan_stage: rawFileWrite
  in_buf: intensity_buf
  base_dir: "{output_dir.as_posix()}"
  file_name: "{output_name}"
  file_ext: bin
  prefix_hostname: false
  num_frames_per_file: 1
  exit_after_n_files: {num_frames}
{extra_writers}"""
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def execute_kotekan(
    config_path: Path,
    kotekan_bin: Optional[Path] = None,
    log_path: Optional[Path] = None,
    dry_run: bool = False,
    timeout_s: Optional[float] = 1800.0,
) -> int:
    """Executes Kotekan pipeline using specified configuration."""
    bin_path = kotekan_bin or find_kotekan_binary()

    if dry_run or bin_path is None or not bin_path.is_file():
        if dry_run:
            bind_addr = os.environ.get("KOTEKAN_BIND_ADDRESS", "127.0.0.1:0")
            print(
                f"[DRY-RUN] Would execute: {bin_path or 'kotekan'} -c {config_path} -b {bind_addr}"
            )
            return 0
        raise FileNotFoundError(
            f"Kotekan binary not found at '{bin_path}'. "
            "Please build Kotekan with CMake or pass --kotekan-bin <path>."
        )

    bin_path = bin_path.resolve()
    # Resolve build directory and repository root from binary path
    build_dir = bin_path.parents[1] if len(bin_path.parents) > 1 else bin_path.parent
    repo_root = bin_path.parents[2] if len(bin_path.parents) > 2 else build_dir.parent

    env = os.environ.copy()
    py_bin_dir = str(Path(sys.executable).resolve().parent)
    env["PATH"] = f"{py_bin_dir}:/usr/bin:{env.get('PATH', '')}"
    ld_candidates = [
        build_dir / "external" / "n2k",
        build_dir / "lib",
        build_dir / "kotekan",
        build_dir,
    ]
    ld_paths = [str(p) for p in ld_candidates if p.is_dir()]
    if "LD_LIBRARY_PATH" in env:
        ld_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths)

    bind_addr = os.environ.get("KOTEKAN_BIND_ADDRESS")
    if not bind_addr:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            bind_addr = f"127.0.0.1:{s.getsockname()[1]}"
    cmd = [str(bin_path), "-c", str(config_path), "-b", bind_addr]
    print(f"\n>>> Executing Kotekan: {' '.join(cmd)}")
    print(f"  * Working directory : {repo_root}")
    print(f"  * LD_LIBRARY_PATH   : {env['LD_LIBRARY_PATH']}")

    t0 = time.perf_counter()
    log_file = None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8")

    rc = -1
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file or subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(repo_root),
            env=env,
            text=True,
            bufsize=1,
        )

        if not log_file and proc.stdout is not None:
            for line in proc.stdout:
                print(f"  [kotekan] {line.rstrip()}")
            proc.stdout.close()

        proc.wait(timeout=timeout_s)
        rc = proc.returncode
    finally:
        if log_file:
            log_file.close()

    elapsed = time.perf_counter() - t0
    print(f">>> Kotekan finished in {elapsed:.2f} s with return code {rc}")

    if rc != 0:
        print(f"\n[ERROR] Kotekan execution failed with return code {rc}")
        if log_path and log_path.is_file():
            try:
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                print(f"[KOTEKAN CORRELATOR LOG DUMP from {log_path}]:")
                print("-" * 75)
                print(log_text.strip() or "(Log file was empty)")
                print("-" * 75)
            except Exception as e:
                print(f"[Warning] Could not read log file {log_path}: {e}")

    return rc
