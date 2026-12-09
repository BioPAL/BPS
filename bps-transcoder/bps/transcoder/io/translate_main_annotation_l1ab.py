# Project: BIOMASS Processing Suite (BPS)
#
# Copyright (c) 2025, ARESYS S.r.l.
# Developed under contract with the European Space Agency (ESA)
#
# SPDX-License-Identifier: MIT

"""Main annotation L1ab translation"""

from pathlib import Path

from bps.common.io.parsing import serialize
from bps.transcoder.io import (
    main_annotation_l1ab,
    reader_core,
    translate_common,
    translate_common_annotation_l1,
)
from bps.transcoder.io.v445 import main_annotation_models_l1ab as v445
from bps.transcoder.io.v450 import main_annotation_models_l1ab as v450
from bps.transcoder.io.v460 import main_annotation_models_l1ab as v460

MainAnnotation = v460.MainAnnotation | v450.MainAnnotation | v445.MainAnnotation
LATEST_VERSION = v460


def translate_main_annotation_l1ab(
    annotation: MainAnnotation,
) -> main_annotation_l1ab.MainAnnotationL1ab:
    """Translate L1ab main annotation file"""
    return main_annotation_l1ab.MainAnnotationL1ab(
        acquisition_information=translate_common_annotation_l1.translate_acquisition_information(
            annotation.acquisition_information
        ),
        sar_image=translate_common_annotation_l1.translate_sar_image(annotation.sar_image),
        instrument_parameters=translate_common_annotation_l1.translate_instrument_parameters(
            annotation.instrument_parameters
        ),
        raw_data_analysis=translate_common_annotation_l1.translate_raw_data_analysis(annotation.raw_data_analysis),
        processing_parameters=translate_common_annotation_l1.translate_processing_parameters(
            annotation.processing_parameters
        ),
        internal_calibration=translate_common_annotation_l1.translate_internal_calibration(
            annotation.internal_calibration
        ),
        rfi_mitigation=translate_common_annotation_l1.translate_rfi_mitigation(annotation.rfi_mitigation),
        doppler_parameters=translate_common_annotation_l1.translate_doppler_parameters(annotation.doppler_parameters),
        radiometric_calibration=translate_common_annotation_l1.translate_radiometric_calibration(
            annotation.radiometric_calibration
        ),
        polarimetric_distortion=translate_common_annotation_l1.translate_polarimetric_distortion(
            annotation.polarimetric_distortion
        ),
        ionosphere_correction=translate_common_annotation_l1.translate_ionosphere_correction(
            annotation.ionosphere_correction
        ),
        geometry=translate_common_annotation_l1.translate_geometry(annotation.geometry),
        quality=translate_common_annotation_l1.translate_quality(annotation.quality),
        annotation_lut=translate_common.translate_layer_list(annotation.annotation_lut),
    )


def translate_main_annotation_l1ab_to_model(
    annotation: main_annotation_l1ab.MainAnnotationL1ab,
) -> LATEST_VERSION.MainAnnotation:
    """Translate L1ab main annotation file"""
    return LATEST_VERSION.MainAnnotation(
        acquisition_information=translate_common_annotation_l1.translate_acquisition_information_to_model(
            annotation.acquisition_information
        ),
        sar_image=translate_common_annotation_l1.translate_sar_image_to_model(annotation.sar_image),
        instrument_parameters=translate_common_annotation_l1.translate_instrument_parameters_to_model(
            annotation.instrument_parameters
        ),
        raw_data_analysis=translate_common_annotation_l1.translate_raw_data_analysis_to_model(
            annotation.raw_data_analysis
        ),
        processing_parameters=translate_common_annotation_l1.translate_processing_parameters_to_model(
            annotation.processing_parameters
        ),
        internal_calibration=translate_common_annotation_l1.translate_internal_calibration_to_model(
            annotation.internal_calibration
        ),
        rfi_mitigation=translate_common_annotation_l1.translate_rfi_mitigation_to_model(annotation.rfi_mitigation),
        doppler_parameters=translate_common_annotation_l1.translate_doppler_parameters_to_model(
            annotation.doppler_parameters
        ),
        radiometric_calibration=translate_common_annotation_l1.translate_radiometric_calibration_to_model(
            annotation.radiometric_calibration
        ),
        polarimetric_distortion=translate_common_annotation_l1.translate_polarimetric_distortion_to_model(
            annotation.polarimetric_distortion
        ),
        ionosphere_correction=translate_common_annotation_l1.translate_ionosphere_correction_to_model(
            annotation.ionosphere_correction
        ),
        geometry=translate_common_annotation_l1.translate_geometry_to_model(annotation.geometry),
        quality=translate_common_annotation_l1.translate_quality_to_model(annotation.quality),
        annotation_lut=translate_common.translate_layer_list_to_model(annotation.annotation_lut),
    )


def read_main_annotation_l1ab(
    file: Path,
) -> main_annotation_l1ab.MainAnnotationL1ab:
    """Read main annotation of l1ab products"""
    main_annotation_model = reader_core.reader(
        file,
        "l1ab",
        [
            ("v460", v460.MainAnnotation),
            ("v450", v450.MainAnnotation),
            ("v445", v445.MainAnnotation),
        ],
    )
    return translate_main_annotation_l1ab(main_annotation_model)


def write_main_annotation_l1ab(
    file: Path,
    annotation: main_annotation_l1ab.MainAnnotationL1ab,
):
    """Write main annotation of l1ab products"""
    main_annotation_model = translate_main_annotation_l1ab_to_model(annotation)
    main_annotation_text = serialize(main_annotation_model)
    file.write_text(main_annotation_text, encoding="utf-8")
