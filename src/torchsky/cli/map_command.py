"""``torchsky map`` — high-SNR image-plane coadd or continuous field render."""

from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, cast

import torch

from ..device import default_compute_device, _to
from torchfits import read
from torchfits import read_header  # noqa: F401
from ..map.field.artifacts import load_field_artifact, save_field_artifact
from ..map.field._core_helpers import estimate_field_domain
from ..map.field.core import make_field_model
from ..map.field.presets import get_field_model_preset
from ..map.field.training import fit_field_model
from ..map.field.types import FieldObservation, FieldSpatialSampling
from ..map.observation import (
    ImageObservation,
)
from ..map.io_utils import write_map_product
from ..map.product import (
    plan_map_product,
    render_field_product,
    stack_product,
)
from ..map.plan import MapPlanV2, build_map_input_identity
from ..map.operators.execution import (
    exact_median_scratch_bytes,
    overlap_background_scratch_bytes,
    sigma_clipped_scratch_bytes,
)

from .._instruments import passbands
from ..filter_profiles import field_observation_spectral_kwargs, resolve_field_bandpass
from ..filter_profiles.field_bandpass import FieldSpectralSource

from ._map_command_inputs import (  # noqa: F401
    _WORKFLOW_DEFAULTS,
    _background_strategy,
    _compute_spatial_tile_hw,
    _field_artifact_identities,
    _field_spectra_from_plan,
    _header_filter_keyword,
    _installed_version,
    _map_bandpass_spec,
    _map_read_device_str,
    _optional_input_identity,
    _probe_image_hdus,
    _resolve_field_observation_spectra,
    _resolve_map_workflow,
    _resolved_path,
    _runtime_manifest,
    _sky_estimator,
    _software_manifest,
    _source_commit,
    _spectral_plan_entry,
    _write_map_plan,
)
from ._map_command_filters import (  # noqa: F401
    _expand_field_inputs,
    _filter_output_path,
    _group_inputs_by_filter,
    _image_hdu_expansion,
    _parse_hdu_spec,
    _per_filter_plan_path,
    _reject_mixed_filters,
    _run_coadd_per_filter,
    _run_field,
    _safe_name,
)
from ._map_command_dispatch import (  # noqa: F401
    _dispatch_map,
    _dispatch_map_from_plan,
    _validate_map_option_matrix,
)


def _known_bands() -> dict[str, tuple[float, float, float, float]]:
    """Ends, pivot and sigma in Angstrom of the bands in torchsky's table of instruments."""
    sigma = 1.0 / math.sqrt(8.0 * math.log(2.0))
    return {
        name.upper(): (
            1e4 * (pivot - width / 2),
            1e4 * (pivot + width / 2),
            1e4 * pivot,
            1e4 * width * sigma,
        )
        for name, (pivot, width) in passbands().items()
    }


def _expand_inputs(patterns: Sequence[str]) -> list[str]:
    out: list[str] = []
    for p in patterns:
        if any(ch in p for ch in "*?[]"):
            out.extend(sorted(glob.glob(p)))
        else:
            out.append(p)
    seen: set[str] = set()
    uniq: list[str] = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def _field_spectral_kwargs(args: argparse.Namespace, band: str) -> dict:
    """Spectral keyword args for :class:`FieldObservation`."""
    source = str(args.field_spectral_source)
    camera = args.svo_facility, args.svo_instrument
    if source == "svo" and args.svo_filter_id is None and None in camera:
        raise SystemExit(
            "torchsky map field: the SVO lists filters by camera. Give --svo-facility and "
            "--svo-instrument, such as Subaru and HSC, or one --svo-filter-id"
        )
    try:
        raw = resolve_field_bandpass(
            source=cast(FieldSpectralSource, source),
            band_name=str(band).strip().upper(),
            builtin_table=_known_bands() if source == "builtin" else {},
            svo_facility=str(args.svo_facility or ""),
            svo_instrument=str(args.svo_instrument or ""),
            svo_filter_id=args.svo_filter_id,
            svo_prefer=cast(Literal["classic", "2025", "any"], str(args.svo_prefer)),
            svo_cache_dir=getattr(args, "svo_cache_dir", None),
            svo_use_cache=not getattr(args, "no_svo_cache", False),
            transmission_path=args.field_transmission,
            transmission_dir=args.field_transmission_dir,
            transmission_unit=cast(
                Literal["angstrom", "nm"], str(args.field_transmission_unit)
            ),
            gaussian_lambda_eff=args.field_gaussian_lambda_eff,
            gaussian_lambda_min=args.field_gaussian_lambda_min,
            gaussian_lambda_max=args.field_gaussian_lambda_max,
            gaussian_sigma=args.field_gaussian_sigma,
        )
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc
    except ValueError as exc:
        raise SystemExit(f"torchsky map field: {exc}") from exc
    fid = raw.get("svo_filter_id")
    if source == "svo" and fid and not getattr(args, "field_quiet_svo", False):
        print(
            f"torchsky map field: SVO bandpass {str(band).upper()} -> {fid}",
            file=sys.stderr,
        )
    return field_observation_spectral_kwargs(raw)


def _paths_to_field_observations(
    paths: Sequence[str],
    *,
    hdu: int | Sequence[int] = 0,
    spectral_kw: dict | Sequence[dict],
    read_device: str,
    weights: Sequence[float] | None = None,
    background_offsets: Sequence[float] | None = None,
    weight_maps: Sequence[str | None] | None = None,
    mask_maps: Sequence[str | None] | None = None,
    weight_hdu: int | str | None = 0,
    mask_hdu: int | str | None = 0,
) -> list[FieldObservation]:
    out: list[FieldObservation] = []
    scalar_weights = list(weights) if weights is not None else [1.0] * len(paths)
    backgrounds = (
        list(background_offsets)
        if background_offsets is not None
        else [0.0] * len(paths)
    )
    wpaths = list(weight_maps) if weight_maps is not None else [None] * len(paths)
    mpaths = list(mask_maps) if mask_maps is not None else [None] * len(paths)
    if len(scalar_weights) != len(paths):
        raise ValueError("weights count must match input path count")
    if len(backgrounds) != len(paths):
        raise ValueError("background_offsets count must match input path count")
    if len(wpaths) != len(paths):
        raise ValueError("weight_maps count must match input path count")
    if len(mpaths) != len(paths):
        raise ValueError("mask_maps count must match input path count")
    spectral_kws = (
        [spectral_kw] * len(paths)
        if isinstance(spectral_kw, dict)
        else list(spectral_kw)
    )
    if len(spectral_kws) != len(paths):
        raise ValueError("spectral_kw count must match input path count")
    hdus: Sequence[int]
    if isinstance(hdu, int):
        hdus = [hdu] * len(paths)
    else:
        hdus = list(hdu)
        if len(hdus) != len(paths):
            raise ValueError(
                "hdus (len={}) count must match paths count ({})".format(
                    len(hdus), len(paths)
                )
            )
    for p, hdu_i, scalar_weight, background_offset, weight_path, mask_path, skw in zip(
        paths, hdus, scalar_weights, backgrounds, wpaths, mpaths, spectral_kws
    ):
        img, hdr = read(p, hdu=hdu_i, return_header=True, device=read_device)
        if img.ndim != 2:
            raise ValueError(f"{p}: expected 2D image")
        weight = torch.ones_like(img, dtype=torch.float32) * float(scalar_weight)
        if weight_path is not None:
            wmap = read(str(weight_path), hdu=weight_hdu, device=read_device)
            if tuple(wmap.shape) != tuple(img.shape):
                raise ValueError(
                    f"{weight_path}: weight map shape {tuple(wmap.shape)} "
                    f"does not match image shape {tuple(img.shape)}"
                )
            weight = weight * _to(wmap, device=img.device, dtype=torch.float32)
        mask = None
        if mask_path is not None:
            mmap = read(str(mask_path), hdu=mask_hdu, device=read_device)
            if tuple(mmap.shape) != tuple(img.shape):
                raise ValueError(
                    f"{mask_path}: mask map shape {tuple(mmap.shape)} "
                    f"does not match image shape {tuple(img.shape)}"
                )
            mask = _to(mmap, device=img.device, dtype=torch.float32)
        out.append(
            FieldObservation(
                image=img,
                header=dict(hdr),
                weight=weight,
                mask=mask,
                background_offset=float(background_offset),
                **skw,
            )
        )
    return out


def _run_coadd(args: argparse.Namespace) -> int:
    _resolve_map_workflow(args)
    clip_sigma = float(getattr(args, "clip_sigma", 4.0))
    clip_iterations = int(getattr(args, "clip_iterations", 3))
    inputs = args.inputs
    if not inputs:
        print("torchsky map: no input files matched", file=sys.stderr)
        return 2
    read_dev = _map_read_device_str(args)

    # Expand MEFs: probe each file for image HDUs and create per-HDU entries.
    resolved_inputs = getattr(args, "_resolved_plan_inputs", None)
    if resolved_inputs is not None:
        expanded = [
            (
                str(item["identity"]["path"]),
                int(item["identity"].get("hdu", 0)),
                float(item.get("weight", 1.0)),
                float(item.get("photometric_scale", 1.0)),
                float(item.get("background_offset", 0.0)),
                item.get("weight_map"),
                bool(
                    item.get(
                        "weight_is_inverse_variance", item.get("weight_map") is not None
                    )
                ),
                item.get("mask_map"),
                item.get("primary_beam_map"),
                item.get("dq_map"),
            )
            for item in resolved_inputs
        ]
    else:
        explicit_scalar_weight = bool(
            getattr(args, "_weights_are_inverse_variance", False)
        )
        dq_maps = getattr(args, "dq_maps", None) or [None] * len(inputs)
        expanded = [
            (
                path,
                hdu,
                float(args.weights[i]),
                float(args.photometric_scales[i]),
                float(args.background_offsets[i]),
                args.weight_maps[i],
                explicit_scalar_weight or args.weight_maps[i] is not None,
                args.mask_maps[i],
                args.primary_beam_maps[i],
                dq_maps[i],
            )
            for i, path, hdu in _image_hdu_expansion(
                inputs, int(args.hdu), announce=True
            )
        ]

    observations = [
        ImageObservation(
            path=path,
            hdu=hdu,
            weight=weight,
            weight_is_inverse_variance=weight_is_inverse_variance,
            photometric_scale=scale,
            background_offset=background,
            weight_path=weight_map,
            weight_hdu=args.weight_map_hdu,
            mask_path=mask_map,
            mask_hdu=args.mask_map_hdu,
            primary_beam_path=primary_beam_map,
            primary_beam_hdu=args.primary_beam_hdu,
            dq_path=dq_map,
            dq_hdu=_parse_hdu_spec(getattr(args, "dq_hdu", "DQ")),
            good_bits=getattr(args, "good_bits", None),
            band_name=getattr(args, "_coadd_band", None),
        )
        for (
            path,
            hdu,
            weight,
            scale,
            background,
            weight_map,
            weight_is_inverse_variance,
            mask_map,
            primary_beam_map,
            dq_map,
        ) in expanded
    ]

    ref_header = None
    replay_header = getattr(args, "_plan_target_header", None)
    if replay_header is not None:
        ref_header = dict(replay_header)
    elif args.reference is not None:
        _, rh = read(
            str(args.reference),
            hdu=args.reference_hdu,
            return_header=True,
            device=read_dev,
        )
        ref_header = dict(rh)

    union_footprint = (
        bool(getattr(args, "union_footprint", False)) and replay_header is None
    )
    reference_index = int(args.plan_reference)
    if not union_footprint and not 0 <= reference_index < len(observations):
        raise SystemExit(
            f"--plan-reference {reference_index} out of range for "
            f"{len(observations)} observations"
        )
    if resolved_inputs is None and len(inputs) > 1:
        band = _reject_mixed_filters(args, inputs, read_device=read_dev)
        args._coadd_band = None if band in (None, "UNKNOWN") else band.upper()

    product = plan_map_product(
        observations,
        reference_index=reference_index,
        header_overrides=ref_header,
        union_footprint=union_footprint,
        footprint_padding=float(getattr(args, "footprint_padding", 1.0)),
        footprint_tolerance_px=float(getattr(args, "footprint_tolerance_px", 0.25)),
        footprint_max_depth=int(getattr(args, "footprint_max_depth", 20)),
        max_footprint_pixels=getattr(args, "max_footprint_pixels", None),
        value_semantics=args.value_semantics,
        device=args.device,
    )

    replay_tile_hw = getattr(args, "_plan_tile_hw", None)
    tile_hw = (
        None
        if replay_tile_hw is None and hasattr(args, "_plan_tile_hw")
        else (
            (int(replay_tile_hw[0]), int(replay_tile_hw[1]))
            if replay_tile_hw is not None
            else _compute_spatial_tile_hw(
                product.shape,
                auto_tile=bool(args.auto_tile),
                tile_pixels=args.tile_pixels,
                tile_above_megapixels=float(args.tile_above_megapixels),
            )
        )
    )
    if tile_hw is not None:
        print(
            f"torchsky map: spatial tiling {tile_hw[0]}×{tile_hw[1]} "
            f"for output {product.shape} pixels",
            file=sys.stderr,
        )
    scratch_required_bytes = 0
    if args.background_mode == "overlap" and len(observations) > 1:
        scratch_required_bytes = overlap_background_scratch_bytes(
            len(observations),
            product.shape,
            stacking_method=str(args.stack),
        )
    elif args.stack in ("median", "sigma_clipped"):
        reducer_shape = (
            product.shape
            if tile_hw is None
            else (
                min(int(tile_hw[0]), int(product.shape[0])),
                min(int(tile_hw[1]), int(product.shape[1])),
            )
        )
        reducer_scratch = (
            exact_median_scratch_bytes
            if args.stack == "median"
            else sigma_clipped_scratch_bytes
        )
        scratch_required_bytes = reducer_scratch(len(observations), reducer_shape)

    plan_path = getattr(args, "plan_json", None)
    if plan_path is not None:
        plan_inputs = []
        for (
            path,
            hdu,
            weight,
            scale,
            background,
            weight_map,
            weight_is_inverse_variance,
            mask_map,
            primary_beam_map,
            dq_map,
        ) in expanded:
            plan_inputs.append(
                {
                    "path": _resolved_path(path),
                    "hdu": int(hdu),
                    "identity": build_map_input_identity(path, hdu=hdu),
                    "weight": float(weight),
                    "weight_is_inverse_variance": bool(weight_is_inverse_variance),
                    "photometric_scale": float(scale),
                    "background_offset": float(background),
                    "weight_map": _resolved_path(weight_map),
                    "weight_identity": _optional_input_identity(
                        weight_map, args.weight_map_hdu
                    ),
                    "mask_map": _resolved_path(mask_map),
                    "mask_identity": _optional_input_identity(
                        mask_map, args.mask_map_hdu
                    ),
                    "primary_beam_map": _resolved_path(primary_beam_map),
                    "primary_beam_identity": _optional_input_identity(
                        primary_beam_map, args.primary_beam_hdu
                    ),
                    "dq_map": _resolved_path(dq_map),
                    "dq_identity": _optional_input_identity(
                        dq_map, _parse_hdu_spec(getattr(args, "dq_hdu", "DQ"))
                    ),
                    "band": getattr(args, "_coadd_band", None),
                }
            )
        payload = {
            "schema_version": 2,
            "method": "coadd",
            "output": _resolved_path(args.output),
            "inputs": plan_inputs,
            "target": {
                "shape": list(product.shape),
                "header": dict(product.target_header),
                "reference": _resolved_path(args.reference),
                "reference_hdu": int(args.reference_hdu),
                "union_footprint": union_footprint,
                "footprint_padding": float(args.footprint_padding),
                "footprint_tolerance_px": float(
                    getattr(args, "footprint_tolerance_px", 0.25)
                ),
                "footprint_max_depth": int(getattr(args, "footprint_max_depth", 20)),
            },
            "execution": {
                "workflow": str(args.workflow),
                "kernel": str(args.kernel),
                "stack": str(args.stack),
                "background_mode": str(args.background_mode),
                "drizzle_pixfrac": float(args.drizzle_pixfrac),
                "clip_sigma": clip_sigma,
                "clip_iterations": clip_iterations,
                "value_semantics": str(args.value_semantics),
                "tile_hw": None if tile_hw is None else list(tile_hw),
                "requested_device": args.device,
                "resolved_device": read_dev,
                "scratch_required_bytes": scratch_required_bytes,
            },
            "requested_products": list(getattr(args, "output_planes", ("SCI",))),
            "software": _software_manifest(),
            "runtime": _runtime_manifest(args, read_dev),
        }
        _write_map_plan(
            Path(plan_path),
            MapPlanV2(payload).to_dict(),
        )

    if getattr(args, "dry_run", False):
        print(
            f"torchsky map: dry-run output_shape={product.shape} "
            f"method=coadd kernel={args.kernel} stack={args.stack} "
            f"workflow={args.workflow} background={args.background_mode} "
            f"value_semantics={args.value_semantics} tiled={tile_hw is not None} "
            f"n_bands={product.n_bands} scratch_bytes={scratch_required_bytes}",
            file=sys.stderr,
        )
        return 0

    background_estimator, overlap_corrector = _background_strategy(args)
    result = stack_product(
        observations,
        product,
        resampling_kernel=args.kernel,
        stacking_method=args.stack,
        drizzle_pixfrac=float(args.drizzle_pixfrac),
        clip_sigma=clip_sigma,
        clip_iterations=clip_iterations,
        spatial_tile_hw=tile_hw,
        device=args.device,
        scratch_dir=getattr(args, "scratch_dir", None),
        background_estimator=background_estimator,
        cross_exposure_sky_corrector=overlap_corrector,
    )
    if not bool(getattr(args, "overwrite", True)) and Path(args.output).exists():
        raise SystemExit(
            f"torchsky map: output exists and --no-overwrite was given: {args.output}"
        )
    written_planes = write_map_product(
        args.output,
        result,
        requested_planes=getattr(args, "output_planes", ("SCI",)),
        overwrite=bool(getattr(args, "overwrite", True)),
    )
    assert result.weight is not None  # coadd products always carry weights
    print(
        f"wrote {args.output} shape={tuple(result.data.shape)} "
        f"mean_weight={float(result.weight.mean().item()):.4f} "
        f"method=coadd kernel={args.kernel} stack={args.stack} "
        f"workflow={args.workflow} background={args.background_mode} "
        f"value_semantics={args.value_semantics} tiled={tile_hw is not None} "
        f"n_bands={result.n_bands} planes={','.join(written_planes)}",
        file=sys.stderr,
    )
    return 0


def _run_field_single(args: argparse.Namespace) -> int:
    read_dev = _map_read_device_str(args)
    resolved_plan_inputs = getattr(args, "_resolved_plan_inputs", None)
    if resolved_plan_inputs is None:
        inputs = _expand_inputs(args.inputs)
        (
            field_paths,
            field_hdus,
            field_weights,
            field_backgrounds,
            field_weight_maps,
            field_mask_maps,
        ) = _expand_field_inputs(
            inputs,
            hdu=args.hdu,
            weights=args.weights,
            background_offsets=args.background_offsets,
            weight_maps=args.weight_maps,
            mask_maps=args.mask_maps,
        )
    else:
        field_paths = [str(item["identity"]["path"]) for item in resolved_plan_inputs]
        field_hdus = [int(item["hdu"]) for item in resolved_plan_inputs]
        field_weights = [
            float(item.get("weight", 1.0)) for item in resolved_plan_inputs
        ]
        field_backgrounds = [
            float(item.get("background_offset", 0.0)) for item in resolved_plan_inputs
        ]
        field_weight_maps = [item.get("weight_map") for item in resolved_plan_inputs]
        field_mask_maps = [item.get("mask_map") for item in resolved_plan_inputs]

    planned_bands = getattr(args, "_plan_observation_bands", None)
    planned_spectral_kws = getattr(args, "_plan_spectral_kws", None)
    if planned_bands is None or planned_spectral_kws is None:
        observation_bands, spectral_kws = _resolve_field_observation_spectra(
            args,
            field_paths,
            field_hdus,
            read_device=read_dev,
        )
    else:
        observation_bands = list(planned_bands)
        spectral_kws = list(planned_spectral_kws)
        if len(observation_bands) != len(field_paths) or len(spectral_kws) != len(
            field_paths
        ):
            raise SystemExit("field plan spectral metadata does not match inputs")
    profiles_by_band: dict[str, dict] = {}
    for band, spectral_kw in zip(observation_bands, spectral_kws, strict=True):
        profiles_by_band.setdefault(band, spectral_kw)
    unique_bands = list(profiles_by_band)
    band_specs = [
        _map_bandpass_spec(band, profiles_by_band[band]) for band in unique_bands
    ]
    band_summary = ",".join(unique_bands)
    planned_model_kind = getattr(args, "_plan_field_model_kind", None)
    requested_model = getattr(args, "field_model", None)
    if planned_model_kind is not None:
        preset_name = getattr(args, "_plan_field_preset", None)
        model_kind = str(planned_model_kind)
        model_kwargs = dict(getattr(args, "_plan_field_model_kwargs", {}))
    elif requested_model is None:
        preset_name = str(getattr(args, "field_preset", "balanced"))
        preset = get_field_model_preset(preset_name)
        model_kind = str(preset.kind)
        model_kwargs = dict(preset.kwargs)
    else:
        preset_name = None
        model_kind = str(requested_model)
        model_kwargs = {}

    # Plan the product — use product pipeline for target planning.
    image_obs = [
        ImageObservation(path=path, hdu=hdu)
        for path, hdu in zip(field_paths, field_hdus)
    ]
    ref_header = getattr(args, "_plan_target_header", None)
    if ref_header is not None:
        ref_header = dict(ref_header)
    elif args.reference is not None:
        _, rh = read(
            str(args.reference),
            hdu=args.reference_hdu,
            return_header=True,
            device=read_dev,
        )
        ref_header = dict(rh)

    product = plan_map_product(
        image_obs,
        bands=band_specs,
        header_overrides=ref_header,
        union_footprint=bool(getattr(args, "union_footprint", False)),
        footprint_padding=float(getattr(args, "footprint_padding", 1.0)),
        footprint_tolerance_px=float(getattr(args, "footprint_tolerance_px", 0.25)),
        footprint_max_depth=int(getattr(args, "footprint_max_depth", 20)),
        max_footprint_pixels=getattr(args, "max_footprint_pixels", None),
        value_semantics="surface_brightness",
        device=args.device,
    )
    h, w = product.shape
    max_px = int(args.field_max_pixels)
    if h * w > max_px:
        raise SystemExit(
            f"field target {h}×{w} exceeds --field-max-pixels={max_px}; "
            "use a smaller subset, coadd first, or increase the limit (memory)."
        )
    th = int(args.field_render_tile)
    render_tiled = h > th or w > th

    resume_path = getattr(args, "resume", None)
    artifact_path = getattr(args, "artifact", None) or resume_path
    plan_path = getattr(args, "plan_json", None)
    plan_payload: dict[str, Any] | None = None
    if plan_path is not None:
        plan_inputs = []
        for (
            path,
            hdu,
            weight,
            background,
            weight_map,
            mask_map,
            observation_band,
        ) in zip(
            field_paths,
            field_hdus,
            field_weights,
            field_backgrounds,
            field_weight_maps,
            field_mask_maps,
            observation_bands,
        ):
            plan_inputs.append(
                {
                    "path": _resolved_path(path),
                    "hdu": int(hdu),
                    "identity": build_map_input_identity(path, hdu=hdu),
                    "weight": float(weight),
                    "background_offset": float(background),
                    "weight_map": _resolved_path(weight_map),
                    "weight_identity": _optional_input_identity(
                        weight_map, args.weight_map_hdu
                    ),
                    "mask_map": _resolved_path(mask_map),
                    "mask_identity": _optional_input_identity(
                        mask_map, args.mask_map_hdu
                    ),
                    "band": observation_band,
                }
            )
        plan_payload = {
            "schema_version": 2,
            "method": "field",
            "output": _resolved_path(args.output),
            "inputs": plan_inputs,
            "target": {
                "shape": [h, w],
                "band_count": len(unique_bands),
                "header": dict(product.target_header),
                "reference": _resolved_path(args.reference),
                "reference_hdu": int(args.reference_hdu),
                "union_footprint": bool(getattr(args, "union_footprint", False)),
                "footprint_padding": float(getattr(args, "footprint_padding", 1.0)),
                "footprint_tolerance_px": float(
                    getattr(args, "footprint_tolerance_px", 0.25)
                ),
                "footprint_max_depth": int(getattr(args, "footprint_max_depth", 20)),
            },
            "spectral": {
                "band": unique_bands[0] if len(unique_bands) == 1 else None,
                "bands": [
                    _spectral_plan_entry(band, profiles_by_band[band])
                    for band in unique_bands
                ],
                "observation_bands": observation_bands,
                "source": str(args.field_spectral_source),
                "spectral_min": (
                    profiles_by_band[unique_bands[0]].get("spectral_min")
                    if len(unique_bands) == 1
                    else None
                ),
                "spectral_max": (
                    profiles_by_band[unique_bands[0]].get("spectral_max")
                    if len(unique_bands) == 1
                    else None
                ),
                "transmission_center": (
                    profiles_by_band[unique_bands[0]].get("transmission_center")
                    if len(unique_bands) == 1
                    else None
                ),
                "transmission_sigma": (
                    profiles_by_band[unique_bands[0]].get("transmission_sigma")
                    if len(unique_bands) == 1
                    else None
                ),
                "transmission_path": _resolved_path(args.field_transmission),
                "transmission_identity": _optional_input_identity(
                    str(args.field_transmission)
                    if args.field_transmission is not None
                    else None,
                    0,
                ),
                "transmission_dir": _resolved_path(args.field_transmission_dir),
                "svo_filter_id": args.svo_filter_id,
            },
            "execution": {
                "field_preset": preset_name,
                "field_model": model_kind,
                "field_model_kwargs": model_kwargs,
                "field_steps": int(args.field_steps),
                "field_learning_rate": float(args.field_lr),
                "field_patch_size": int(args.field_patch_size),
                "field_patches_per_observation": int(args.field_patches_per_obs),
                "field_observations_per_step": int(args.field_obs_per_step),
                "field_spectral_samples": int(args.field_spectral_samples),
                "field_spatial_sampling": str(
                    getattr(args, "field_spatial_sampling", "center")
                ),
                "field_amp_dtype": str(getattr(args, "field_amp", "none")),
                "field_render_tile": th if render_tiled else None,
                "requested_device": args.device,
                "resolved_device": read_dev,
                "artifact": _resolved_path(artifact_path),
                "artifact_identities": _field_artifact_identities(artifact_path),
            },
            "requested_products": list(getattr(args, "output_planes", ("SCI",))),
            "software": _software_manifest(),
            "runtime": _runtime_manifest(args, read_dev),
        }
        _write_map_plan(
            Path(plan_path),
            MapPlanV2(plan_payload).to_dict(),
        )

    if getattr(args, "dry_run", False):
        n_obs = len(field_paths)
        print(
            f"torchsky map: dry-run output_shape={h}×{w} method=field "
            f"model={model_kind} bands={band_summary} render_tiled={render_tiled} "
            f"spatial_sampling={getattr(args, 'field_spatial_sampling', 'center')} "
            f"observations={n_obs} steps={getattr(args, 'field_steps', 0)} "
            f"device={torch.device(args.device) if args.device else default_compute_device()}",
            file=sys.stderr,
        )
        return 0

    fields = _paths_to_field_observations(
        field_paths,
        hdu=field_hdus,
        spectral_kw=spectral_kws,
        read_device=read_dev,
        weights=field_weights,
        background_offsets=field_backgrounds,
        weight_maps=field_weight_maps,
        mask_maps=field_mask_maps,
        weight_hdu=args.weight_map_hdu,
        mask_hdu=args.mask_map_hdu,
    )
    print(
        f"torchsky map field: {len(fields)} observation(s), "
        f"bands={band_summary}, model={model_kind}, "
        f"device={torch.device(args.device) if args.device else default_compute_device()}",
        file=sys.stderr,
    )
    domain = estimate_field_domain(fields, coord_mode="sphere_xyz")
    loaded_artifact = None
    input_identities: list[Mapping[str, Any]] | None = (
        [
            build_map_input_identity(path, hdu=hdu)
            for path, hdu in zip(field_paths, field_hdus)
        ]
        if artifact_path is not None
        else []
    )
    if resume_path is not None:
        loaded_artifact = load_field_artifact(resume_path, device=args.device)
        if loaded_artifact.manifest.payload["input_identities"] != input_identities:
            raise SystemExit("field artifact inputs do not match the requested inputs")
        if (
            requested_model is not None
            and loaded_artifact.manifest.model_kind != model_kind
        ):
            raise SystemExit("--field-model does not match the resumed artifact")
        model = loaded_artifact.model
        domain = loaded_artifact.manifest.domain
        model_kind = str(loaded_artifact.manifest.model_kind)
        model_kwargs = loaded_artifact.manifest.model_kwargs
        preset_name = loaded_artifact.manifest.payload["fit_config"].get("field_preset")
    else:
        model = make_field_model(cast(Any, model_kind), domain, **model_kwargs)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"torchsky map field: domain centre=({domain.center_ra_deg:.2f}°, {domain.center_dec_deg:.2f}°) "
        f"spatial_scale={domain.spatial_scale_deg:.4f}° "
        f"wavelength=[{domain.wavelength_center - domain.wavelength_scale:.0f}, "
        f"{domain.wavelength_center + domain.wavelength_scale:.0f}] Å "
        f"params={total_params:,}",
        file=sys.stderr,
    )
    patch = int(args.field_patch_size)
    steps = int(args.field_steps)
    fit_options = {
        "steps": steps,
        "lr": float(args.field_lr),
        "training_patch_size": None if patch <= 0 else patch,
        "training_patches_per_observation": int(args.field_patches_per_obs),
        "observations_per_step": min(len(fields), int(args.field_obs_per_step)),
        "device": args.device,
        "amp_dtype": str(getattr(args, "field_amp", "none")),
        "amp_scaler_state": (
            loaded_artifact.amp_scaler_state if loaded_artifact is not None else None
        ),
        "optimizer_state": (
            loaded_artifact.optimizer_state if loaded_artifact is not None else None
        ),
        "sampling_rng_state": (
            loaded_artifact.sampling_rng_state if loaded_artifact is not None else None
        ),
    }
    artifact_render_only = bool(getattr(args, "_artifact_render_only", False)) or (
        resume_path is not None and int(args.field_steps) == 0
    )
    fit_result = None
    if not artifact_render_only:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None
            print(
                "torchsky map field: tqdm not installed — install 'tqdm' for progress bars",
                file=sys.stderr,
            )
        if tqdm is None:
            fit_result = fit_field_model(fields, model, **fit_options)
        else:
            bar = tqdm(total=steps, desc="field fit", unit="step", file=sys.stderr)

            def _progress_callback(step_idx: int, loss_val: float) -> None:
                bar.update(1)
                bar.set_postfix(loss=f"{loss_val:.4f}")

            try:
                fit_result = fit_field_model(
                    fields,
                    model,
                    **fit_options,
                    _progress_callback=_progress_callback,
                )
            finally:
                bar.close()
    if fit_result is not None:
        model = fit_result.model
        if loaded_artifact is not None:
            fit_result.completed_steps += loaded_artifact.completed_steps
    if artifact_path is not None and not artifact_render_only:
        if fit_result is None:
            raise RuntimeError("field fitting did not return resumable state")
        operator_names = (
            list(fit_result.operator_bundle.enabled_operator_names())
            if fit_result.operator_bundle is not None
            else []
        )
        save_field_artifact(
            artifact_path,
            model=model,
            model_kind=cast(Any, model_kind),
            model_kwargs=model_kwargs,
            domain=domain,
            operator_manifest={"enabled_operators": operator_names},
            calibration_manifest={
                "background_offsets": [float(value) for value in field_backgrounds],
            },
            fit_config={
                "field_preset": preset_name,
                "steps": int(fit_result.completed_steps),
                "learning_rate": float(args.field_lr),
                "patch_size": patch,
                "patches_per_observation": int(args.field_patches_per_obs),
                "observations_per_step": min(len(fields), int(args.field_obs_per_step)),
                "spectral_samples": int(args.field_spectral_samples),
                "amp_dtype": str(getattr(args, "field_amp", "none")),
                "observation_bands": observation_bands,
                "validation_split": [],
            },
            input_identities=input_identities,
            fit_result=fit_result,
            overwrite=resume_path is not None,
        )
        if plan_payload is not None and plan_path is not None:
            plan_payload["execution"]["artifact_identities"] = (
                _field_artifact_identities(artifact_path)
            )
            _write_map_plan(
                Path(plan_path),
                MapPlanV2(plan_payload).to_dict(),
            )
    model.eval()
    result = render_field_product(
        model,
        product,
        num_spectral_samples=int(args.field_spectral_samples),
        spatial_sampling=cast(
            FieldSpatialSampling,
            str(getattr(args, "field_spatial_sampling", "center")),
        ),
        spatial_tile_hw=(th, th) if render_tiled else None,
    )
    if not bool(getattr(args, "overwrite", True)) and Path(args.output).exists():
        raise SystemExit(
            f"torchsky map: output exists and --no-overwrite was given: {args.output}"
        )
    written_planes = write_map_product(
        args.output,
        result,
        requested_planes=getattr(args, "output_planes", ("SCI",)),
        overwrite=bool(getattr(args, "overwrite", True)),
    )
    print(
        f"wrote {args.output} shape={tuple(result.data.shape)} method=field "
        f"model={model_kind} bands={band_summary} "
        f"spatial_sampling={getattr(args, 'field_spatial_sampling', 'center')} "
        f"planes={','.join(written_planes)}",
        file=sys.stderr,
    )
    return 0


def register_map_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "map",
        help="High-SNR sky map: coadd (SWarp/drizzle-like) or continuous field render",
        description=(
            "Build a pixelized coadd or fit and render a continuous sky field from "
            "FITS observations. Select the workflow with --method coadd or --method field."
        ),
        epilog=(
            "Examples:\n"
            "  torchsky map coadd.fits exposure1.fits exposure2.fits\n"
            "  torchsky map field.fits exposure*.fits --method field --field-model sine "
            "--field-steps 200 --device cuda"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("output", help="Output FITS path (or directory with --per-filter)")
    p.add_argument(
        "inputs",
        nargs="*",
        help="Input FITS images (paths or globs); omit with --from-plan",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned output shape without writing a map",
    )
    p.add_argument(
        "--plan-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Atomically write the resolved map plan before compute",
    )
    p.add_argument(
        "--from-plan",
        type=Path,
        default=None,
        metavar="PATH",
        help="Replay a validated schema-v2 plan; only output/scratch may change",
    )
    p.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Scratch location for spillable reducers and large products",
    )
    p.add_argument(
        "--output-planes",
        nargs="+",
        choices=("SCI", "WHT", "IVAR", "CTX", "MASK", "NEXP", "NCORR", "DQ"),
        default=("SCI", "WHT", "IVAR", "MASK", "NEXP"),
        help=(
            "Requested output planes, recorded in plan-v2 "
            "(default: SCI WHT IVAR MASK NEXP; CTX and DQ are opt-in)"
        ),
    )
    p.add_argument(
        "--method",
        choices=("coadd", "field"),
        default="coadd",
        help="coadd: resample+stack; field: fit continuous field then render to grid",
    )
    p.add_argument(
        "--workflow",
        choices=tuple(_WORKFLOW_DEFAULTS),
        default="native",
        help="Calibrated map workflow preset; explicit controls override it",
    )
    p.add_argument("--hdu", default=0, type=int, help="Input image HDU index")
    p.add_argument(
        "--weights",
        default=None,
        nargs="*",
        type=float,
        help=(
            "Per-input scalar inverse-variance weights; when omitted, unit relative "
            "coadd weights do not produce IVAR"
        ),
    )
    p.add_argument(
        "--photometric-scales",
        default=None,
        nargs="*",
        type=float,
        help="Per-input coadd calibration scale applied as scale * (image - background)",
    )
    p.add_argument(
        "--background-offsets",
        default=None,
        nargs="*",
        type=float,
        help="Per-input background offsets; coadd subtracts them, fields model them in rendering",
    )
    p.add_argument(
        "--background-mode",
        choices=("none", "per-exposure", "overlap"),
        default=None,
        help="Background policy; default is selected by --workflow",
    )
    p.add_argument(
        "--sky-method",
        default="mesh",
        choices=("mesh", "polynomial"),
        help="Sky model type (default: mesh)",
    )
    p.add_argument(
        "--sky-statistic",
        default="huber",
        choices=("median", "huber", "tukey"),
        help="Sky per-cell statistic (default: huber)",
    )
    p.add_argument(
        "--sky-block-size",
        type=int,
        default=128,
        help="Mesh block size in pixels (mesh method, default: 128)",
    )
    p.add_argument(
        "--sky-mesh-filter",
        default="median",
        choices=("median", "gaussian", "none"),
        help="Mesh post-filter (mesh method, default: median)",
    )
    p.add_argument(
        "--sky-mesh-filter-size",
        type=int,
        default=3,
        help="Mesh post-filter kernel size (mesh method, default: 3)",
    )
    p.add_argument(
        "--sky-interpolate",
        default="bicubic",
        choices=("bilinear", "bicubic"),
        help="Mesh-to-image interpolation (mesh method, default: bicubic)",
    )
    p.add_argument(
        "--sky-order",
        type=int,
        default=3,
        help="Polynomial degree (polynomial method, default: 3)",
    )
    p.add_argument(
        "--weight-maps",
        default=None,
        nargs="*",
        help="Per-input FITS weight maps; multiplied by --weights when set",
    )
    p.add_argument(
        "--weight-map-hdu",
        default=0,
        type=int,
        help="HDU index for all --weight-maps",
    )
    p.add_argument(
        "--mask-maps",
        default=None,
        nargs="*",
        help="Per-input FITS mask maps; nonzero pixels contribute",
    )
    p.add_argument(
        "--mask-map-hdu",
        default=0,
        type=int,
        help="HDU index for all --mask-maps",
    )
    p.add_argument(
        "--dq-maps",
        default=None,
        nargs="*",
        help="Per-input DQ bitmask maps; rejected bits follow --dq-policy",
    )
    p.add_argument(
        "--dq-hdu",
        default="DQ",
        metavar="HDU",
        help="HDU name or index for all --dq-maps (default: DQ)",
    )
    p.add_argument(
        "--good-bits",
        type=int,
        default=None,
        metavar="MASK",
        help=(
            "Bits that must be zero for a pixel to contribute when a mask map is "
            "read as a bitmask (instead of a boolean/weight mask)"
        ),
    )
    p.add_argument(
        "--primary-beam-maps",
        default=None,
        nargs="*",
        help="Per-input primary-beam maps for coadd weighting",
    )
    p.add_argument(
        "--primary-beam-hdu",
        default=None,
        type=int,
        help="HDU index for all --primary-beam-maps; default follows torchsky image read",
    )
    p.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="FITS whose WCS+shape define the output grid",
    )
    p.add_argument(
        "--reference-hdu",
        default=0,
        type=int,
        help="Zero-based image HDU index in --reference (default: 0)",
    )
    p.add_argument(
        "--plan-reference",
        type=int,
        default=0,
        help="Which input (0-based) defines grid when --reference omitted (coadd/field)",
    )
    p.add_argument(
        "--stack",
        dest="stack",
        default=None,
        choices=("weighted_mean", "mean", "median", "sigma_clipped"),
        help="Stacking after resampling (coadd)",
    )
    p.add_argument(
        "--clip-sigma",
        type=float,
        default=4.0,
        help="Robust sigma threshold for --stack=sigma_clipped (default: 4)",
    )
    p.add_argument(
        "--clip-iterations",
        type=int,
        default=3,
        help="Maximum iterations for --stack=sigma_clipped (default: 3)",
    )
    p.add_argument(
        "--kernel",
        default=None,
        choices=(
            "nearest",
            "bilinear",
            "bicubic",
            "lanczos3",
            "lanczos5",
            "mitchell_netravali",
            "catmull_rom",
            "fft_shift",
            "fft_diagonal_affine",
            "periodic_linear_affine",
            "fft_linear_affine",
            "drizzle_point",
            "drizzle_square",
            "conservative_polygon",
        ),
        help="Resampling kernel (coadd); drizzle_* uses native forward-drizzle when available",
    )
    p.add_argument(
        "--drizzle-pixfrac",
        type=float,
        default=1.0,
        help="Drizzle pixfrac when using drizzle_* kernels (coadd)",
    )
    p.add_argument(
        "--value-semantics",
        default="surface_brightness",
        choices=("surface_brightness", "flux"),
        help="Input pixel value meaning used for area scaling (default: surface_brightness)",
    )
    p.add_argument(
        "--auto-tile",
        dest="auto_tile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tile large outputs into spatial chunks (coadd); use --no-auto-tile to disable",
    )
    p.add_argument(
        "--tile-pixels",
        type=int,
        default=None,
        help="Force tile height=width in pixels (coadd); implies tiling",
    )
    p.add_argument(
        "--tile-above-megapixels",
        type=float,
        default=32.0,
        help="With --auto-tile, tile when H×W exceeds this many megapixels (coadd)",
    )
    p.add_argument(
        "--field-preset",
        choices=("fast", "balanced", "spectral", "operator_constrained"),
        default="balanced",
        help="Supported field recipe (default: balanced)",
    )
    p.add_argument(
        "--field-amp",
        choices=("none", "float16", "bfloat16"),
        default="none",
        help="Opt-in CUDA autocast precision with local gradient scaling",
    )
    p.add_argument(
        "--field-model",
        dest="field_model",
        default=None,
        metavar="MODEL",
        help="Experimental raw field model kind; overrides --field-preset",
    )
    p.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="Save a safe resumable field artifact directory",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume model, optimizer, and RNG state from a field artifact",
    )
    p.add_argument(
        "--field-band",
        dest="field_band",
        default=None,
        metavar="BAND",
        help="Filter name for the field bandpass, e.g. F277W",
    )
    p.add_argument(
        "--field-spectral-source",
        dest="field_spectral_source",
        choices=("svo", "builtin", "file", "gaussian"),
        default="svo",
        help=(
            "How to set FieldObservation spectral metadata: "
            "svo=astroquery SVO FPS (default; needs pip install astroquery), "
            "builtin=torchsky's table of instruments, by its names of the bands, "
            "file=two-column wavelength transmission table, "
            "gaussian=effective wavelength + min/max (Gaussian sigma from width or --field-gaussian-sigma)"
        ),
    )
    p.add_argument(
        "--svo-facility",
        default=None,
        help="SVO get_filter_list facility, e.g. JWST (--field-spectral-source=svo)",
    )
    p.add_argument(
        "--svo-instrument",
        default=None,
        help="SVO get_filter_list instrument, e.g. NIRCam (--field-spectral-source=svo)",
    )
    p.add_argument(
        "--svo-filter-id",
        default=None,
        metavar="ID",
        help=(
            "Exact SVO filterID (e.g. JWST/NIRCam.F277W); if set, transmission is "
            "downloaded for this ID (--field-band still labels band_name)"
        ),
    )
    p.add_argument(
        "--svo-prefer",
        choices=("classic", "2025", "any"),
        default="classic",
        help="When multiple SVO rows match a band token, prefer classic vs NIRCam2025",
    )
    p.add_argument(
        "--svo-cache-dir",
        type=Path,
        default=None,
        help="Directory to cache downloaded SVO filter curves (defaults to $TORCHSKY_SVO_CACHE or ~/.cache/torchsky/svo)",
    )
    p.add_argument(
        "--no-svo-cache",
        action="store_true",
        help="Disable reading or writing persistent local disk cache for SVO filter profiles",
    )
    p.add_argument(
        "--field-transmission",
        dest="field_transmission",
        type=Path,
        default=None,
        metavar="PATH",
        help="Two-column wavelength, transmission file (--field-spectral-source=file)",
    )
    p.add_argument(
        "--field-transmission-dir",
        dest="field_transmission_dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory with {BAND}.txt|dat|csv per filter (--per-filter + file source)"
        ),
    )
    p.add_argument(
        "--field-transmission-unit",
        dest="field_transmission_unit",
        choices=("angstrom", "nm"),
        default="angstrom",
        help="Wavelength unit in --field-transmission file columns",
    )
    p.add_argument(
        "--field-gaussian-lambda-eff",
        dest="field_gaussian_lambda_eff",
        type=float,
        default=None,
        metavar="ANGSTROM",
        help="Effective wavelength (Å) for gaussian spectral source",
    )
    p.add_argument(
        "--field-gaussian-lambda-min",
        dest="field_gaussian_lambda_min",
        type=float,
        default=None,
        metavar="ANGSTROM",
        help="Bandpass lower edge (Å) for gaussian spectral source",
    )
    p.add_argument(
        "--field-gaussian-lambda-max",
        dest="field_gaussian_lambda_max",
        type=float,
        default=None,
        metavar="ANGSTROM",
        help="Bandpass upper edge (Å) for gaussian spectral source",
    )
    p.add_argument(
        "--field-gaussian-sigma",
        dest="field_gaussian_sigma",
        type=float,
        default=None,
        metavar="ANGSTROM",
        help="Gaussian transmission sigma (Å); default from lambda_max-lambda_min FWHM",
    )
    p.add_argument(
        "--field-quiet-svo",
        dest="field_quiet_svo",
        action="store_true",
        help="Do not log resolved SVO filterID to stderr",
    )
    p.add_argument(
        "--field-steps",
        dest="field_steps",
        type=int,
        default=80,
        metavar="N",
        help="Number of field-optimization steps (default: 80)",
    )
    p.add_argument(
        "--field-lr",
        dest="field_lr",
        type=float,
        default=5.0e-3,
        metavar="RATE",
        help="Field optimizer learning rate (default: 0.005)",
    )
    p.add_argument(
        "--field-patch-size",
        dest="field_patch_size",
        type=int,
        default=64,
        metavar="PIXELS",
        help="Training crop size in pixels; 0 = full frame each step",
    )
    p.add_argument(
        "--field-patches-per-obs",
        dest="field_patches_per_obs",
        type=int,
        default=2,
        metavar="N",
        help="Training patches sampled from each observation per step (default: 2)",
    )
    p.add_argument(
        "--field-obs-per-step",
        dest="field_obs_per_step",
        type=int,
        default=2,
        metavar="N",
        help="Observations sampled for each field-optimization step (default: 2)",
    )
    p.add_argument(
        "--field-spectral-samples",
        dest="field_spectral_samples",
        type=int,
        default=9,
        metavar="N",
        help="Quadrature samples across each observation passband (default: 9)",
    )
    p.add_argument(
        "--field-spatial-sampling",
        dest="field_spatial_sampling",
        choices=("center", "gauss_legendre_2x2"),
        default="center",
        help=(
            "Detector-pixel sampling for field rendering: center (fast) or "
            "gauss_legendre_2x2 (anti-aliased pixel average)"
        ),
    )
    p.add_argument(
        "--field-render-tile",
        dest="field_render_tile",
        type=int,
        default=512,
        metavar="PIXELS",
        help="spatial_tile_hw for render when the field map is larger than this",
    )
    p.add_argument(
        "--field-max-pixels",
        dest="field_max_pixels",
        type=int,
        default=2048 * 2048,
        metavar="N",
        help="Refuse field rendering if output grid exceeds this many pixels",
    )
    p.add_argument(
        "--per-filter",
        action="store_true",
        help=(
            "Group inputs by FITS FILTER and write one product per filter "
            "(coadd and field). Without it, inputs from different filters are rejected."
        ),
    )
    p.add_argument(
        "--union-footprint",
        dest="union_footprint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto-compute output WCS from union bounding box of all input footprints "
            "(like SWarp). Use --no-union-footprint to use the first input as reference."
        ),
    )
    p.add_argument(
        "--footprint-padding",
        type=float,
        default=1.0,
        help="Whole-pixel padding factor for the union footprint (default: 1.0 = exact)",
    )
    p.add_argument(
        "--footprint-tolerance-px",
        type=float,
        default=0.25,
        help="Maximum curved-WCS boundary chord error in target pixels",
    )
    p.add_argument(
        "--footprint-max-depth",
        type=int,
        default=20,
        help="Maximum adaptive boundary subdivision depth; failure is closed",
    )
    p.add_argument(
        "--max-footprint-pixels",
        type=int,
        default=None,
        help="Refuse targets exceeding this many pixels (memory guard, coadd/field)",
    )
    p.add_argument(
        "--overwrite",
        dest="overwrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overwrite an existing output file (use --no-overwrite to fail instead)",
    )
    p.add_argument(
        "--device",
        default=None,
        metavar="DEVICE",
        help=(
            "Tensor device for FITS I/O and map math (e.g. cuda, cuda:1, cpu). "
            "Default: CUDA when available else CPU; also settable via TORCHSKY_DEVICE."
        ),
    )
    p.set_defaults(handler=_dispatch_map)
