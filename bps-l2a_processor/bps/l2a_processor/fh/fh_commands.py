# Project: BIOMASS Processing Suite (BPS)
#
# Copyright (c) 2025, ARESYS S.r.l.
# Developed under contract with the European Space Agency (ESA)
#
# SPDX-License-Identifier: MIT

"""
FH commands
-----------
"""

from copy import deepcopy
from datetime import datetime
from itertools import combinations
from pathlib import Path

import bps.l2a_processor
import numba as nb
import numpy as np
from bps.common import bps_logger
from bps.common.fnf_utils import FnFMask
from bps.common.io import common
from bps.l2a_processor.core.aux_pp2_2a import (
    AuxProcessingParametersL2A,
    MinMaxNumType,
    MinMaxType,
)
from bps.l2a_processor.core.joborder_l2a import L2aJobOrder
from bps.l2a_processor.core.translate_job_order import L2A_OUTPUT_PRODUCT_FH
from bps.l2a_processor.fh import BPS_L2A_FH_PROCESSOR_NAME
from bps.l2a_processor.fh.fh_dual_baseline_utils import (
    clip_coherence_modulus,
    estimate_polinsar_rg_decor_phi0_from_slc_pair,
    get_acquisition_pairs_3_6_days,
    get_baseline_matrix_indices,
    select_dual_baseline_coherences,
)
from bps.l2a_processor.l2a_common_functionalities import (
    averaging_windows_sizes,
    build_filtering_sparse_matrices,
    check_lat_lon_orientation,
    fnf_annotation,
    geocoding,
    geocoding_update_dem_coordinates,
    get_dgg_sampling,
    mpmb_covariance_estimation,
    parallel_reinterpolate,
    refine_dgg_search_tiles,
)
from bps.transcoder.io import common_annotation_l2l3, main_annotation_l2a_fh
from bps.transcoder.sarproduct.biomass_l2aproduct import (
    BIOMASSL2aLutAdsFH,
    BIOMASSL2aProductFH,
    BIOMASSL2aProductMeasurement,
)
from bps.transcoder.sarproduct.biomass_l2aproduct_writer import (
    AVERAGING_FACTOR_QUICKLOOKS,
    COMPRESSION_EXIF_CODES_LERC_ZSTD,  # LERC, ZSTD
    DECIMATION_FACTOR_QUICKLOOKS,
    FLOAT_NODATA_VALUE,
    INT_NODATA_VALUE,
    BIOMASSL2aProductWriter,
)
from bps.transcoder.sarproduct.biomass_stackproduct import BIOMASSStackProduct
from bps.transcoder.sarproduct.l2_annotations import (
    COORDINATE_REFERENCE_SYSTEM,
    ground_corner_points,
)
from bps.transcoder.utils.dgg_utils import create_dgg_sampling_dict, dgg_search_tiles
from netCDF4 import Dataset
from perseo_core.timing import PreciseDateTime
from scipy.ndimage import median_filter, uniform_filter

LIGHTSPEED = 299792458


class FH:
    """Forest height L2a Processor"""

    def __init__(
        self,
        job_order: L2aJobOrder,
        aux_pp2_2a: AuxProcessingParametersL2A,
        working_dir: Path,
        stack_products_list: list[BIOMASSStackProduct],
        scs_axes_dict: tuple[np.ndarray, np.ndarray, PreciseDateTime],
        scs_pol_list_calibrated: list[list[np.ndarray]],
        stack_lut_list: list[Dataset],
        stack_lut_axes_dict: dict,
        primary_image_index: int,
        acquisition_paths_selected_not_sorted: list[Path],
        mission_phase_id: str,
        fnf: FnFMask,
        latlon_coverage: list[float],
        forest_coverage_percentage: float,
        basin_id_list: list[str],
    ) -> None:
        """
        Parameters
        ----------
        job_order: L2aJobOrder
            content of the job order XML file
        aux_pp2_2a: AuxProcessingParametersL2A
            content of the AUX PP 2A XML file
        working_dir: Path
            working directory
        stack_products_list: List[BIOMASSStackProduct]
            list of all the acqisition products paths contained in the stack,
            two or three, as already selected by int_subsetting
        scs_axes_dict: Tuple[np.ndarray, np.ndarray, PreciseDateTime]
            input scs stack product data axes. retrived from str_image main annotation xml,
            the dictionary contains:
                self.scs_axes_dict["scs_axes_dict["scs_axis_sr_s"]"]: np.ndarray
                    slant range temporal axis, in seconds
                self.scs_axes_dict["scs_axes_dict["scs_axis_az_s"]"]: np.ndarray
                    azimuth temporal axis, in seconds
                self.scs_axes_dict["scs_axes_dict["scs_axis_az_mjd"]"]: PreciseDateTime
                    azimuth temporal axis, in MJD
        scs_pol_list_calibrated: List[List[np.ndarray]]
            Same data content from stack_products_list, but calibrated and reshaped:
            calibrated and reshaped scs data, if calibration is enabled;
            or just stack_products_list scs data reshaped if not.
                list with P=3 polarizations (in the order HH, XX, VV),
                each containing a list with M=2 or 3 acquisitions,
                each of dimensions [N_az x N_rg]
        stack_lut_list = List[Dataset]
            list of look up tables related to the stack product
            same cardinality of stack_products_list
        stack_lut_axes_dict: Dict
            Lut axes, one specific for each LUT
        primary_image_index: int
            it is a zero-based index of the primary image:
            the index is respect the order as found in the stack_products_list (NOT baselines-sorted)
        acquisition_paths_selected_not_sorted: List[Path]
            Path of each stack product acquisition, ordered as the stack_products_list
        mission_phase_id: str
            it can be INT, TOM, depending on the number of acquisitions found in input job order
        fnf: FnFMask,
            forest-non-forest mask object, containing fnf itself and axis definitions
            the map is a cut over footprint, of the whole FNF
        latlon_coverage: List[float]
            latitude/Longitude coverage, in degrees
            [lat_min, lat_max, lon_min, lon_max]
        forest_coverage_percentage: float
            forest coverage percentage
        basin_id_list: list[str]:
            List of Basin IDs
        """

        self.job_order = job_order
        self.aux_pp2_2a = aux_pp2_2a
        self.working_dir = working_dir
        self.stack_products_list = stack_products_list
        self.scs_axes_dict = scs_axes_dict
        self.scs_pol_list_calibrated = scs_pol_list_calibrated
        self.stack_lut_list = stack_lut_list
        self.mission_phase_id = mission_phase_id
        self.fnf = fnf
        self.latlon_coverage = latlon_coverage
        self.forest_coverage_percentage = forest_coverage_percentage
        self.basin_id_list = basin_id_list
        self.stack_lut_axes_dict = stack_lut_axes_dict
        self.primary_image_index = primary_image_index
        self.acquisition_paths_selected_not_sorted = acquisition_paths_selected_not_sorted
        self.output_baseline = 0  # set after from job order

    def _initialize_processing(self):
        """Initialize the FH L2a processing"""

        self.processing_start_time = PreciseDateTime.now()
        bps_logger.info("%s started", BPS_L2A_FH_PROCESSOR_NAME)

        self.product_path = self.job_order.output_directory

        if self.job_order.output_baselines is not None:
            for output_product, output_baseline in zip(self.job_order.output_products, self.job_order.output_baselines):
                if output_product == L2A_OUTPUT_PRODUCT_FH:
                    self.output_baseline = output_baseline

        self.product_type = L2A_OUTPUT_PRODUCT_FH

    def _core_processing(self):
        """Execute core FH L2a processing"""

        # vertical_wavenumbers:
        vertical_wavenumbers = [lut["waveNumbers"].astype(np.float64) for lut in self.stack_lut_list]

        # Coherence Estimation
        average_azimuth_velocity = np.mean(
            [
                np.linalg.norm(velocity)
                for velocity in self.stack_products_list[self.primary_image_index].general_sar_orbit[0].velocity_vector
            ]
        )

        (
            coherence_for_baseline_combinations,
            vertical_wavenumbers,  # Terrain corrected
            range_dem_slope_rad,  # terrain_slope_rad
            cos_terrain_corrected_incidence_angle,
            resolution_rg,
            axis_az_subsampling_indexes,
            axis_rg_subsampling_indexes,
            size_uniform_filter,
        ) = coherence_estimation(
            self.scs_pol_list_calibrated,
            self.scs_axes_dict["scs_axis_sr_s"],
            self.scs_axes_dict["scs_axis_az_s"],
            [
                [lut["denoisingHH"].astype(np.float64) for lut in self.stack_lut_list],
                [lut["denoisingXX"].astype(np.float64) for lut in self.stack_lut_list],
                [lut["denoisingVV"].astype(np.float64) for lut in self.stack_lut_list],
            ],
            [lut["sigmaNought"] for lut in self.stack_lut_list],
            np.deg2rad(self.stack_lut_list[self.primary_image_index]["rangeTerrainSlope"].astype(np.float32)),
            np.deg2rad(self.stack_lut_list[self.primary_image_index]["incidenceAngle"].astype(np.float32)),
            vertical_wavenumbers,
            self.stack_lut_axes_dict["axis_primary_sr_s"],
            self.stack_lut_axes_dict["axis_primary_az_s"],
            self.stack_products_list[self.primary_image_index].sampling_constants_list[0].brg_hz,
            self.stack_products_list[self.primary_image_index].sampling_constants_list[0].baz_hz,
            average_azimuth_velocity,
            self.aux_pp2_2a.fh.snr_decorrelation_compensation_flag,
            self.aux_pp2_2a.fh.product_resolution,
            self.aux_pp2_2a.fh.upsampling_factor,
            self.aux_pp2_2a.fh.vertical_wavenumber_valid_values_limits,
            self.aux_pp2_2a.fh.pol_in_sarground_phase_correction_flag,
            self.aux_pp2_2a.fh.spectral_decorrelation_compensation_flag,
            self.aux_pp2_2a.fh.coherence_estimation_resolution_factor,
        )

        forest_height, forest_height_quality = forest_height_inversion(
            coherence_for_baseline_combinations,
            resolution_rg,
            vertical_wavenumbers,
            range_dem_slope_rad,
            self.aux_pp2_2a.fh.residual_decorrelation,
            self.aux_pp2_2a.fh.vertical_reflectivity_default_profile,
            self.aux_pp2_2a.fh.vertical_reflectivity_option.value,
            self.aux_pp2_2a.fh.model_inversion.value,
            self.aux_pp2_2a.fh.normalised_height_estimation_range,
            self.aux_pp2_2a.fh.normalised_wavenumber_estimation_range,
            self.aux_pp2_2a.fh.ground_to_volume_ratio_range,
            self.aux_pp2_2a.fh.temporal_decorrelation_estimation_range,
            self.aux_pp2_2a.fh.spectral_decorrelation_compensation_flag,
            cos_terrain_corrected_incidence_angle,
            self.aux_pp2_2a.fh.temporal_decorrelation_ground_to_volume_ratio,
            self.aux_pp2_2a.fh.three_days_pair_vertical_wavenumber_limits,
            self.aux_pp2_2a.fh.six_days_pair_vertical_wavenumber_limits,
        )

        def nan_uniform_filter(data, size, method="mean"):
            valid = np.isfinite(data)
            data_filled = np.where(valid, data, 0)

            if method == "mean":
                numerator = uniform_filter(data_filled, size=size, mode="constant", cval=0.0)
                denominator = uniform_filter(valid.astype(float), size=size, mode="constant", cval=0.0)
            if method == "median":
                numerator = median_filter(data_filled, size=size, mode="constant", cval=0.0)
                denominator = median_filter(valid.astype(float), size=size, mode="constant", cval=0.0)

            # Valid-pixel fraction below which a window counts as empty. Fractions are k / size**2 (k = valid pixels), so the
            # smallest non-empty one is 1 / size**2; half of it sits halfway between that and 0 and rejects the ~1e-16
            # rounding residue left by the running sums of uniform_filter in the empty regions.
            min_valid_fraction = 0.5 / size**2
            result = np.divide(
                numerator,
                denominator,
                out=np.full_like(numerator, np.nan),
                where=denominator > min_valid_fraction,
            )
            return result

        if self.aux_pp2_2a.fh.forest_masking_flag:
            bps_logger.info(
                "Radar Coordinates Forest Height FnF Masking (using SKP Calibration Phase Screen Quality LUT)"
            )
            forest_mask = parallel_reinterpolate(
                [self.stack_lut_list[self.primary_image_index]["skpCalibrationPhaseScreenQuality"]],
                self.stack_lut_axes_dict["axis_primary_az_s"],
                self.stack_lut_axes_dict["axis_primary_sr_s"],
                self.scs_axes_dict["scs_axis_az_s"][axis_az_subsampling_indexes],
                self.scs_axes_dict["scs_axis_sr_s"][axis_rg_subsampling_indexes],
                fill_value=0,
            )[0]
            forest_height = np.where(forest_mask, forest_height, np.nan)

        forest_height = nan_uniform_filter(
            forest_height,
            size=size_uniform_filter,
            method=self.aux_pp2_2a.fh.forest_height_averaging_method.value,
        )
        forest_height_quality = nan_uniform_filter(
            forest_height_quality,
            size=size_uniform_filter,
            method=self.aux_pp2_2a.fh.forest_height_averaging_method.value,
        )

        bps_logger.info(
            "Interpolation of incidence angle, elevation angle and range, azimuth DEM Slopes over LUTs axis"
        )
        # height, latitude, longitude are already interpolated
        luts_interpolated_list = parallel_reinterpolate(
            [
                self.stack_lut_list[self.primary_image_index]["incidenceAngle"].astype(np.float32),
                self.stack_lut_list[self.primary_image_index]["elevationAngle"].astype(np.float32),
                self.stack_lut_list[self.primary_image_index]["rangeTerrainSlope"].astype(np.float32),
                self.stack_lut_list[self.primary_image_index]["azimuthTerrainSlope"].astype(np.float32),
            ],
            self.stack_lut_axes_dict["axis_primary_az_s"],
            self.stack_lut_axes_dict["axis_primary_sr_s"],
            self.scs_axes_dict["scs_axis_az_s"][axis_az_subsampling_indexes],  # sub,
            self.scs_axes_dict["scs_axis_sr_s"][axis_rg_subsampling_indexes],  # sub,
        )

        # Get the DGG sampling parameters, needed for the geocoding step:
        # Check the orientation of FNF lat lon axis and keep this convention in the L2a product.
        # Get the DGG sampling parameters, needed for the geocoding step:
        # Check the orientation of FNF lat lon axis and keep this convention in the L2a product.
        invert_latitude, invert_longitude = check_lat_lon_orientation(self.fnf.lat_axis, self.fnf.lon_axis)
        (
            dgg_latitude_axis_deg,
            dgg_longitude_axis_deg,
        ) = get_dgg_sampling(
            self.latlon_coverage,
            create_dgg_sampling_dict(L2A_OUTPUT_PRODUCT_FH),
            invert_latitude,
            invert_longitude,
        )

        incidence_angle_rad = np.deg2rad(luts_interpolated_list[0])
        k = 1 - np.tan(range_dem_slope_rad) / np.tan(incidence_angle_rad)
        forest_height_tomo = forest_height / k

        # Geocoding step 1/2: update DEM coordinates
        (
            delaunay,
            dgg_latitude_mesh_rad,
            dgg_longitude_mesh_rad,
            dem_valid_values_mask,
            dem_for_lut,
            latitude_deg_for_lut,
            longitude_deg_for_lut,
            _height_above_dem_m,  # is the foresth height updated in P1
        ) = geocoding_update_dem_coordinates(
            self.stack_lut_list[self.primary_image_index]["height"],
            self.stack_lut_list[self.primary_image_index]["latitude"],
            self.stack_lut_list[self.primary_image_index]["longitude"],
            self.stack_lut_axes_dict["axis_primary_az_s"],
            self.stack_lut_axes_dict["axis_primary_sr_s"],
            self.scs_axes_dict["scs_axis_az_s"][axis_az_subsampling_indexes],  # sub
            self.scs_axes_dict["scs_axis_sr_s"][axis_rg_subsampling_indexes],  # sub
            self.scs_axes_dict["scs_axis_az_mjd"][axis_az_subsampling_indexes],  # sub
            self.stack_products_list[self.primary_image_index].general_sar_orbit[0],  # SV
            forest_height_tomo,
            np.deg2rad(dgg_latitude_axis_deg),
            np.deg2rad(dgg_longitude_axis_deg),
        )

        bps_logger.info("Geocoding forest height and quality:")
        # Pass both foresth height and quality in a list, in order to compute it faster in a single Delaunay call
        # Geocoding forest_height which already is the estimated forest height in P1 position
        geocoded_list = geocoding(
            [forest_height, forest_height_quality],
            delaunay,
            dgg_latitude_mesh_rad,
            dgg_longitude_mesh_rad,
            dem_valid_values_mask,
            fill_value=FLOAT_NODATA_VALUE,
        )

        bps_logger.info(
            "Geocoding of DEM, latitude, longitude, incidence and elevation angles, range and azimuth DEM Slopes for LUTs annotation"
        )
        luts_geocoded_list = geocoding(
            [
                dem_for_lut,  # height
                latitude_deg_for_lut,  # latitude
                longitude_deg_for_lut,  # longitude
                luts_interpolated_list[0],  # incidenceAngle
                luts_interpolated_list[1],  # elevationAngle
                luts_interpolated_list[2],  # rangeTerrainSlope
                luts_interpolated_list[3],  # azimuthTerrainSlope
            ],
            delaunay,
            dgg_latitude_mesh_rad,
            dgg_longitude_mesh_rad,
            dem_valid_values_mask,
            fill_value=FLOAT_NODATA_VALUE,
        )
        del luts_interpolated_list

        lut_dict = {}
        for lut_name, lut_geocoded in zip(
            [
                "height",
                "latitude",
                "longitude",
                "incidenceAngle",
                "elevationAngle",
                "rangeTerrainSlope",
                "azimuthTerrainSlope",
            ],
            luts_geocoded_list,
        ):
            lut_dict[lut_name] = lut_geocoded.astype(np.float32)
            lut_dict[lut_name][~np.isfinite(lut_dict[lut_name])] = FLOAT_NODATA_VALUE
        del luts_geocoded_list

        # Filling the output dictionary for GN
        # Casting back to float32 all the float data before saving
        # Geocoded list contains forest height at index 0 and quality at index 1
        # For consistency with other processors, put each MDS in a list (in GN there are three values in each list)
        processed_data_dict = {"fh": [], "quality": []}
        processed_data_dict["fh"].append(geocoded_list[0].astype(np.float32))
        processed_data_dict["quality"].append(geocoded_list[1].astype(np.float32))
        del geocoded_list  # free memory

        # Geocode a data mask of ones, to be used for the FNF mask masking over the data footprint
        # Pass it as a list, and get list [0] element
        footprint_mask_geocoded = geocoding(
            [np.ones(forest_height.shape, dtype=int)],
            delaunay,
            dgg_latitude_mesh_rad,
            dgg_longitude_mesh_rad,
            dem_valid_values_mask,
            fill_value=0,
        )[0].astype(bool)

        # Discard values
        bps_logger.info(
            f"    discarding estimations out of AUX PP2 2A uncertainty valid values limits [{self.aux_pp2_2a.fh.uncertainty_valid_values_limits.min}%, {self.aux_pp2_2a.fh.uncertainty_valid_values_limits.max}%]:"
        )

        float_no_data_values_mask = processed_data_dict["quality"][0] == FLOAT_NODATA_VALUE
        uncertainity_mask = np.logical_or(
            processed_data_dict["quality"][0] < self.aux_pp2_2a.fh.uncertainty_valid_values_limits.min,
            processed_data_dict["quality"][0] > self.aux_pp2_2a.fh.uncertainty_valid_values_limits.max,
        )
        num_nans_before_removal = np.sum(float_no_data_values_mask)

        processed_data_dict["fh"][0][uncertainity_mask] = FLOAT_NODATA_VALUE
        processed_data_dict["quality"][0][uncertainity_mask] = FLOAT_NODATA_VALUE

        num_uncertainity_removed_pixels = np.sum(uncertainity_mask) - num_nans_before_removal

        size_fh = processed_data_dict["fh"][0].size
        bps_logger.warning(
            f"        {num_uncertainity_removed_pixels / size_fh * 100:2.3f}% of pixels removed (pixels out of uncertainty valid values limits)"
        )

        bps_logger.info(
            f"    discarding estimations out of AUX PP2 2A lower height limit {self.aux_pp2_2a.fh.lower_height_limit} [m]:"
        )

        num_under_lower_height_limit = np.sum(
            processed_data_dict["fh"][0] < self.aux_pp2_2a.fh.lower_height_limit
        ) - np.sum(uncertainity_mask)

        lower_height_limit_mask = processed_data_dict["fh"][0] < self.aux_pp2_2a.fh.lower_height_limit

        processed_data_dict["fh"][0][lower_height_limit_mask] = FLOAT_NODATA_VALUE
        processed_data_dict["quality"][0][lower_height_limit_mask] = FLOAT_NODATA_VALUE

        bps_logger.warning(
            f"        {num_under_lower_height_limit / size_fh * 100:2.3f}% of pixels removed (pixels under lower height limit)"
        )

        # Footprint mask for quick looks transparency
        fh_for_footprint = np.copy(processed_data_dict["fh"][0].squeeze())
        fh_for_footprint[fh_for_footprint == FLOAT_NODATA_VALUE] = np.nan
        if AVERAGING_FACTOR_QUICKLOOKS > 1:
            fh_for_footprint = fh_for_footprint[::DECIMATION_FACTOR_QUICKLOOKS, ::DECIMATION_FACTOR_QUICKLOOKS]

        footprint_mask_for_quicklooks = np.logical_not(np.isnan(fh_for_footprint))

        # FNF annotation step
        lut_dict["fnf"] = fnf_annotation(
            self.fnf,
            dgg_latitude_axis_deg,
            dgg_longitude_axis_deg,
            self.aux_pp2_2a.general.forest_mask_interpolation_threshold,
        )
        lut_dict["fnf"]["fnf"][np.logical_not(footprint_mask_geocoded)] = INT_NODATA_VALUE

        processed_data_dict["fh"][0][np.isnan(processed_data_dict["fh"][0])] = FLOAT_NODATA_VALUE
        processed_data_dict["fh"][0][np.isinf(processed_data_dict["fh"][0])] = FLOAT_NODATA_VALUE
        processed_data_dict["quality"][0][np.isnan(processed_data_dict["quality"][0])] = FLOAT_NODATA_VALUE
        processed_data_dict["quality"][0][np.isinf(processed_data_dict["quality"][0])] = FLOAT_NODATA_VALUE

        return (
            processed_data_dict,
            dgg_latitude_axis_deg.astype(np.float32),
            dgg_longitude_axis_deg.astype(np.float32),
            lut_dict,
            footprint_mask_for_quicklooks,
        )

    def _fill_product_for_writing(self, lut_dict):
        # Search the tiles falling in the STA bounding box
        (
            _,
            _,
            _,
            tiles_dict,
        ) = dgg_search_tiles(self.latlon_coverage, True)
        # Refine the above search, searching the tiles footprints falling in the STA footprint
        self.tile_id_list = refine_dgg_search_tiles(
            tiles_dict,
            np.array(self.stack_products_list[self.primary_image_index].footprint)[:, 0],
            np.array(self.stack_products_list[self.primary_image_index].footprint)[:, 1],
        )

        self.radar_carrier_frequency = 435000000.0

        lut_dict["fnf_metadata"] = BIOMASSL2aLutAdsFH.LutMetadata(
            first_sample=1,
            first_line=1,
            samples_interval=1,
            lines_interval=1,
            pixelType="8 bit Unsigned Integer",
            no_data_value=INT_NODATA_VALUE,
            projection=common.ProjectionType.LATITUDE_LONGITUDE_BASED_ON_DGG.value,
            coordinateReferenceSystem=COORDINATE_REFERENCE_SYSTEM,
            geodeticReferenceFrame=common.GeodeticReferenceFrameType.WGS84.value,
        )

        lut_dict["geometric_metadata"] = BIOMASSL2aLutAdsFH.LutMetadata(
            first_sample=1,
            first_line=1,
            samples_interval=1,
            lines_interval=1,
            pixelType="32 bit Float",
            no_data_value=FLOAT_NODATA_VALUE,
            projection=common.ProjectionType.LATITUDE_LONGITUDE_BASED_ON_DGG.value,
            coordinateReferenceSystem=COORDINATE_REFERENCE_SYSTEM,
            geodeticReferenceFrame=common.GeodeticReferenceFrameType.WGS84.value,
        )
        lut_dict["geometric_metadata"].least_significant_digit = np.uint8(
            self.aux_pp2_2a.fh.compression_options.ads.geometric_luts.least_significant_digit
        )

        # COG metadata
        # fill common fileds for FH and quality
        meta_data_temp = [
            BIOMASSL2aProductMeasurement.MetadataCOG(
                swath=common.SwathType.S1.value,
                tile_id_list=self.tile_id_list,
                basin_id_list=self.basin_id_list,
                compression=COMPRESSION_EXIF_CODES_LERC_ZSTD,  #  [LERC, ZSTD]
                image_description="",
                software="",
                dateTime=self.processing_start_time.isoformat(timespec="microseconds")[:-1],
            )
            for idx in range(2)
        ]

        # specific fileds for FH and FH Quality
        meta_data = {
            "fh": deepcopy(meta_data_temp[0]),
            "quality": deepcopy(meta_data_temp[1]),
        }

        meta_data["fh"].image_description = (
            f"BIOMASS L2a {self.product_type}" + ": " + common.PixelRepresentationType.FOREST_HEIGHT_M.value
        )

        meta_data["quality"].image_description = (
            f"BIOMASS L2a {self.product_type}" + ": " + common.PixelRepresentationType.FOREST_HEIGHT_QUALITY.value
        )

        return lut_dict, meta_data

    def _write_to_output(
        self,
        processed_data_dict,
        dgg_latitude_axis,
        dgg_longitude_axis,
        lut_dict,
        footprint_mask_for_quicklooks,
    ):
        """Write output FH L2a product"""

        # lat_min, lat_max, lon_min, lon_max]
        footprint = [
            self.stack_products_list[self.primary_image_index].footprint[0][0],
            self.stack_products_list[self.primary_image_index].footprint[0][1],
            self.stack_products_list[self.primary_image_index].footprint[1][0],
            self.stack_products_list[self.primary_image_index].footprint[1][1],
            self.stack_products_list[self.primary_image_index].footprint[2][0],
            self.stack_products_list[self.primary_image_index].footprint[2][1],
            self.stack_products_list[self.primary_image_index].footprint[3][0],
            self.stack_products_list[self.primary_image_index].footprint[3][1],
        ]

        lut_dict, metadata_dict = self._fill_product_for_writing(lut_dict)
        self.processing_stop_time = PreciseDateTime.now()

        # Fill input objects for BIOMASSL2aProductFD initialization:
        # measurement,
        # main_ads_product,
        # main_ads_raster_image,
        # main_ads_input_information,
        # main_ads_processing_parameters,
        # lut_ads,

        # measurement object
        measurement = BIOMASSL2aProductMeasurement(
            dgg_latitude_axis,
            dgg_longitude_axis,
            processed_data_dict,
            metadata_dict,
        )

        # main_ads_product
        orbit_direction_str = self.stack_products_list[self.primary_image_index].orbit_direction
        if orbit_direction_str not in ["ASCENDING", "DESCENDING"]:
            raise ValueError(f"Invalid orbit direction: {orbit_direction_str}")
        orbit_direction = (
            common.OrbitPassType.ASCENDING if orbit_direction_str == "ASCENDING" else common.OrbitPassType.DESCENDING
        )

        start_time_l1c = self.stack_products_list[0].start_time
        stop_time_l1c = self.stack_products_list[0].stop_time
        for l1c_product in self.stack_products_list:
            start_time_l1c = min(start_time_l1c, l1c_product.start_time)
            stop_time_l1c = max(stop_time_l1c, l1c_product.stop_time)
        assert start_time_l1c is not None
        assert stop_time_l1c is not None

        primary_product = self.stack_products_list[self.primary_image_index]
        swath_name = primary_product.swath_list[0]
        swath = common.SwathType(swath_name)

        assert primary_product.global_coverage_id is not None
        assert primary_product.major_cycle_id is not None
        assert primary_product.track_number is not None
        assert primary_product.frame_number is not None
        assert primary_product.platform_heading is not None

        absolute_orbit_numbers = []
        datatake_ids = []
        for product in self.stack_products_list:
            assert product.orbit_number is not None
            assert product.datatake_id is not None
            absolute_orbit_numbers.append(product.orbit_number)
            datatake_ids.append(product.datatake_id)

        main_ads_product = common_annotation_l2l3.BIOMASSL2aMainADSproduct(
            mission=common.MissionType.BIOMASS,
            tile_id_list=self.tile_id_list,
            basin_id_list=self.basin_id_list,
            product_type=common.ProductType.from_l2_joborder_tag(self.product_type),
            start_time=start_time_l1c,
            stop_time=stop_time_l1c,
            radar_carrier_frequency=self.radar_carrier_frequency,
            mission_phase_id=common.MissionPhaseIdtype(self.mission_phase_id),
            sensor_mode=common.SensorModeType.MEASUREMENT,
            global_coverage_id=primary_product.global_coverage_id,
            swath=swath,
            major_cycle_id=primary_product.major_cycle_id,
            absolute_orbit_number=absolute_orbit_numbers,
            relative_orbit_number=primary_product.track_number,
            orbit_pass=orbit_direction,
            datatake_id=datatake_ids,
            frame=primary_product.frame_number,
            platform_heading=primary_product.platform_heading,
            baseline=self.output_baseline,
            forest_coverage_percentage=self.forest_coverage_percentage,
        )

        # main_ads_raster_image
        projection = common.ProjectionType.LATITUDE_LONGITUDE_BASED_ON_DGG
        datum = common.DatumType(
            coordinate_reference_system=COORDINATE_REFERENCE_SYSTEM,
            geodetic_reference_frame=common.GeodeticReferenceFrameType.WGS84,
        )
        pixel_representation = common_annotation_l2l3.PixelRepresentationChoiceType(
            fh=common.PixelRepresentationType.FOREST_HEIGHT_M,
            quality=common.PixelRepresentationType.FOREST_HEIGHT_QUALITY,
        )
        pixel_type = common_annotation_l2l3.PixelTypeChoiceType(
            float_pixel_type=common.PixelTypeType.VALUE_32_BIT_FLOAT
        )

        no_data_value = common_annotation_l2l3.NoDataValueChoiceType(float_no_data_value=FLOAT_NODATA_VALUE)
        main_ads_raster_image = common_annotation_l2l3.BIOMASSL2aMainADSRasterImage(
            footprint,
            dgg_latitude_axis[0],
            dgg_longitude_axis[0],
            dgg_latitude_axis[1] - dgg_latitude_axis[0],
            dgg_longitude_axis[1] - dgg_longitude_axis[0],
            len(dgg_latitude_axis),
            len(dgg_longitude_axis),
            projection,
            datum,
            pixel_representation,
            pixel_type,
            no_data_value,
        )

        # main_ads_input_information
        polarisation_list = [
            common.PolarisationType.HH,
            common.PolarisationType.VH,
            common.PolarisationType.VV,
        ]
        acquisition_list = []
        overall_product_quality_indices = []
        for idx, acq_folder_name in enumerate(self.acquisition_paths_selected_not_sorted):
            quality = self.stack_products_list[idx].stack_quality
            assert quality is not None
            overall_product_quality_indices.append(quality.overall_product_quality_index)
            reference_image = (
                idx == self.primary_image_index
            )  # primary image index is ordered as the acquisitions (not sorted)

            sta_quality_parameters_list = []
            assert self.stack_products_list[0].stack_quality is not None
            assert self.stack_products_list[0].stack_quality.sta_quality_parameters_list is not None
            for param in self.stack_products_list[0].stack_quality.sta_quality_parameters_list:
                sta_quality_parameters_list.append(
                    common_annotation_l2l3.StaQualityParametersType(
                        invalid_l1a_data_samples=param.invalid_l1a_data_samples,
                        rfi_decorrelation=param.rfi_decorrelation,
                        rfi_decorrelation_threshold=param.rfi_decorrelation_threshold,
                        faraday_decorrelation=param.faraday_decorrelation,
                        faraday_decorrelation_threshold=param.faraday_decorrelation_threshold,
                        invalid_residual_shifts_fraction=param.invalid_residual_shifts_ratio,
                        residual_shifts_quality_threshold=param.residual_shifts_quality_threshold,
                        invalid_ground_phases_screen_estimates_fraction=param.invalid_skp_calibration_phase_screen_ratio,
                        ground_phases_screen_quality_threshold=param.skp_calibration_phase_screen_quality_threshold,
                        skp_decomposition_index=param.skp_decomposition_index,
                        polarisation=param.polarization,
                    )
                )

            sta_quality = common_annotation_l2l3.StaQualityType(
                overall_product_quality_index=quality.overall_product_quality_index,
                sta_quality_parameters_list=sta_quality_parameters_list,
            )

            acquisition_list.append(
                common_annotation_l2l3.AcquisitionType(
                    folder_name=acq_folder_name.name,
                    sta_quality=sta_quality,
                    reference_image=reference_image,
                )
            )

        is_int_and_nominal = np.logical_and(
            self.mission_phase_id == "INT",
            len(self.acquisition_paths_selected_not_sorted) == 3,
        )
        is_tom_and_nominal = np.logical_and(
            self.mission_phase_id == "TOM",
            len(self.acquisition_paths_selected_not_sorted) == 7,
        )

        # Compute height of ambiguity from the average wavenumbers
        vertical_wavenumbers = [lut["waveNumbers"].astype(np.float64) for lut in self.stack_lut_list]
        average_wavenumbers = [np.nanmean(vw) for vw in vertical_wavenumbers]

        vertical_wavenumbers_info = common.MinMaxTypeWithUnit(
            min=float(min(average_wavenumbers)),
            max=float(max(average_wavenumbers)),
            units=common.UomType.RAD_M,
        )

        wavenumber_spacings = np.abs(np.diff(average_wavenumbers))
        hoa_max = 2 * np.pi / min(wavenumber_spacings)
        hoa_min = 2 * np.pi / max(wavenumber_spacings)
        height_of_ambiguity_info = common.MinMaxTypeWithUnit(
            min=float(hoa_min),
            max=float(hoa_max),
            units=common.UomType.M,
        )

        main_ads_input_information = common_annotation_l2l3.BIOMASSL2aMainADSInputInformation(
            common.ProductType.from_l2_joborder_tag(self.product_type),
            overall_products_quality_index=(0 if sum(overall_product_quality_indices) == 0 else 1),
            nominal_stack=str(np.logical_or(is_int_and_nominal, is_tom_and_nominal)).lower(),
            polarisation_list=polarisation_list,
            projection=projection,
            footprint=footprint,
            vertical_wavenumbers=vertical_wavenumbers_info,
            height_of_ambiguity=height_of_ambiguity_info,
            acquisition_list=acquisition_list,
        )

        # main_ads_processing_parameters
        general_configuration = common_annotation_l2l3.GeneralConfigurationParametersType(
            apply_calibration_screen=common_annotation_l2l3.CalibrationScreenType(
                self.aux_pp2_2a.general.apply_calibration_screen.value
            ),
            forest_coverage_threshold=self.aux_pp2_2a.general.forest_coverage_threshold,
            forest_mask_interpolation_threshold=self.aux_pp2_2a.general.forest_mask_interpolation_threshold,
            subsetting_rule=common_annotation_l2l3.SubsettingRuleType(self.aux_pp2_2a.general.subsetting_rule.value),
            polarisation_combination_method=self.aux_pp2_2a.general.polarisation_combination_method,
        )

        compression_options_fh = main_annotation_l2a_fh.CompressionOptionsL2AFH(
            mds=main_annotation_l2a_fh.CompressionOptionsL2AFH.Mds(
                fh=main_annotation_l2a_fh.CompressionFactorMaxZErrorType(
                    compression_factor=self.aux_pp2_2a.fh.compression_options.mds.fh.compression_factor,
                    max_z_error=self.aux_pp2_2a.fh.compression_options.mds.fh.max_z_error,
                ),
                quality=main_annotation_l2a_fh.CompressionFactorMaxZErrorType(
                    compression_factor=self.aux_pp2_2a.fh.compression_options.mds.quality.compression_factor,
                    max_z_error=self.aux_pp2_2a.fh.compression_options.mds.quality.max_z_error,
                ),
            ),
            ads=main_annotation_l2a_fh.CompressionOptionsL2AFH.Ads(
                fnf=main_annotation_l2a_fh.CompressionFactorType(
                    compression_factor=self.aux_pp2_2a.fh.compression_options.ads.fnf.compression_factor
                ),
                geometric_luts=main_annotation_l2a_fh.CompressionFactorLeastSignificantDigitType(
                    compression_factor=self.aux_pp2_2a.fh.compression_options.ads.geometric_luts.compression_factor,
                    least_significant_digit=self.aux_pp2_2a.fh.compression_options.ads.geometric_luts.least_significant_digit,
                ),
            ),
            mds_block_size=self.aux_pp2_2a.fh.compression_options.mds_block_size,
            ads_block_size=self.aux_pp2_2a.fh.compression_options.ads_block_size,
        )

        normalised_height_estimation_range = common.MinMaxType(
            min=self.aux_pp2_2a.fh.normalised_height_estimation_range.min,
            max=self.aux_pp2_2a.fh.normalised_height_estimation_range.max,
        )
        normalised_wavenumber_estimation_range = common_annotation_l2l3.MinMaxNumType(
            min=self.aux_pp2_2a.fh.normalised_wavenumber_estimation_range.min,
            max=self.aux_pp2_2a.fh.normalised_wavenumber_estimation_range.max,
            num=self.aux_pp2_2a.fh.normalised_wavenumber_estimation_range.num,
        )
        ground_to_volume_ratio_range = common_annotation_l2l3.MinMaxNumType(
            min=self.aux_pp2_2a.fh.ground_to_volume_ratio_range.min,
            max=self.aux_pp2_2a.fh.ground_to_volume_ratio_range.max,
            num=self.aux_pp2_2a.fh.ground_to_volume_ratio_range.num,
        )
        temporal_decorrelation_estimation_range = common_annotation_l2l3.MinMaxNumType(
            min=self.aux_pp2_2a.fh.temporal_decorrelation_estimation_range.min,
            max=self.aux_pp2_2a.fh.temporal_decorrelation_estimation_range.max,
            num=self.aux_pp2_2a.fh.temporal_decorrelation_estimation_range.num,
        )

        uncertainty_valid_values_limits = common.MinMaxType(
            min=self.aux_pp2_2a.fh.uncertainty_valid_values_limits.min,
            max=self.aux_pp2_2a.fh.uncertainty_valid_values_limits.max,
        )
        vertical_wavenumber_valid_values_limits = common.MinMaxType(
            min=self.aux_pp2_2a.fh.vertical_wavenumber_valid_values_limits.min,
            max=self.aux_pp2_2a.fh.vertical_wavenumber_valid_values_limits.max,
        )
        three_days_pair_vertical_wavenumber_limits = common.MinMaxType(
            min=self.aux_pp2_2a.fh.three_days_pair_vertical_wavenumber_limits.min,
            max=self.aux_pp2_2a.fh.three_days_pair_vertical_wavenumber_limits.max,
        )
        six_days_pair_vertical_wavenumber_limits = common.MinMaxType(
            min=self.aux_pp2_2a.fh.six_days_pair_vertical_wavenumber_limits.min,
            max=self.aux_pp2_2a.fh.six_days_pair_vertical_wavenumber_limits.max,
        )

        main_ads_processing_parameters = main_annotation_l2a_fh.BIOMASSL2aMainADSProcessingParametersFH(
            bps.l2a_processor.__version__,
            self.processing_start_time,
            general_configuration,
            compression_options_fh,
            self.aux_pp2_2a.fh.vertical_reflectivity_option.value,
            self.aux_pp2_2a.fh.model_inversion.value,
            self.aux_pp2_2a.fh.spectral_decorrelation_compensation_flag,
            self.aux_pp2_2a.fh.snr_decorrelation_compensation_flag,
            self.aux_pp2_2a.fh.forest_masking_flag,
            self.aux_pp2_2a.fh.pol_in_sarground_phase_correction_flag,
            normalised_height_estimation_range,
            normalised_wavenumber_estimation_range,
            ground_to_volume_ratio_range,
            temporal_decorrelation_estimation_range,
            self.aux_pp2_2a.fh.temporal_decorrelation_ground_to_volume_ratio,
            self.aux_pp2_2a.fh.residual_decorrelation,
            self.aux_pp2_2a.fh.product_resolution,
            self.aux_pp2_2a.fh.coherence_estimation_resolution_factor,
            uncertainty_valid_values_limits,
            vertical_wavenumber_valid_values_limits,
            three_days_pair_vertical_wavenumber_limits,
            six_days_pair_vertical_wavenumber_limits,
            self.aux_pp2_2a.fh.lower_height_limit,
            self.aux_pp2_2a.fh.forest_height_averaging_method.value,
            self.aux_pp2_2a.fh.upsampling_factor,
            self.aux_pp2_2a.fh.vertical_reflectivity_default_profile.tolist(),
        )

        # lut_ads
        lut_ads = BIOMASSL2aLutAdsFH(
            lut_fnf=lut_dict["fnf"]["fnf"],
            lut_latitude=lut_dict["latitude"],
            lut_longitude=lut_dict["longitude"],
            lut_dem=lut_dict["height"],
            lut_incidence_angle=lut_dict["incidenceAngle"],
            lut_elevation_angle=lut_dict["elevationAngle"],
            lut_range_dem_slope=lut_dict["rangeTerrainSlope"],
            lut_azimuth_dem_slope=lut_dict["azimuthTerrainSlope"],
            lut_fnf_metadata=lut_dict["fnf_metadata"],
            lut_geometric_metadata=lut_dict["geometric_metadata"],
        )

        # Initialize FH Product
        product_to_write = BIOMASSL2aProductFH(
            measurement,
            main_ads_product,
            main_ads_raster_image,
            main_ads_input_information,
            main_ads_processing_parameters,
            lut_ads,
            product_doi=self.aux_pp2_2a.fh.l2aFHProductDOI,
        )

        # Write to file the FH Product
        write_obj = BIOMASSL2aProductWriter(
            product_to_write,
            self.product_path,
            bps.l2a_processor.BPS_L2A_PROCESSOR_NAME,
            bps.l2a_processor.__version__,
            [acq.name for acq in self.job_order.input_stack_acquisitions],
            ground_corner_points(dgg_latitude_axis, dgg_longitude_axis),
            self.job_order.aux_pp2_2a_path.name,
            self.job_order.fnf_directory.name,
            footprint_mask_for_quicklooks,
        )
        write_obj.write()

    def run_l2a_fh_processing(self):
        """Performs processing as described in job order.

        Parameters
        ----------

        Returns
        -------
        """

        self._initialize_processing()

        (
            processed_data_dict,
            dgg_latitude_axis,
            dgg_longitude_axis,
            lut_dict,
            footprint_mask_for_quicklooks,
        ) = self._core_processing()

        self._write_to_output(
            processed_data_dict,
            dgg_latitude_axis,
            dgg_longitude_axis,
            lut_dict,
            footprint_mask_for_quicklooks,
        )

        processing_stop_time = PreciseDateTime.now()
        elapsed_time = processing_stop_time - self.processing_start_time
        bps_logger.info(
            "%s total processing time: %.3f s",
            BPS_L2A_FH_PROCESSOR_NAME,
            elapsed_time,
        )


def coherence_estimation(
    scs_pol_list: list[list[np.ndarray]],
    scs_axis_sr_s: list[np.ndarray],
    scs_axis_az_s: list[np.ndarray],
    denoising_pol_list: list[list[np.ndarray]],
    sigma_nought_list: list[np.ndarray],
    terrain_slope_rad: np.ndarray,
    incidence_angle_rad: np.ndarray,
    vertical_wavenumber_list: list[np.ndarray],
    lut_axis_sr_s: np.ndarray,
    lut_axis_az_s: np.ndarray,
    b_rg: float,
    b_az: float,
    average_az_velocity: float,
    snr_decorr_compensation_flag: bool,
    product_resolution: float,
    upsampling_factor: int,
    vertical_wavenumber_valid_values_limits: MinMaxType,
    pol_in_sarground_phase_correction_flag: bool,
    spectral_decorr_compensation_flag: bool,
    coherence_estimation_resolution_factor: int,
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    int,
]:
    """
    Coherence estimation

    Parameters
    ----------
    scs_pol_list: List[List[np.ndarray]]
        Stack of calibrated scs data
        list with P=3 polarizations (in the order HH, XP, VV),
        each containing a list with M=2 or 3 acquisitions,
        each of dimensions [N_az x N_rg]
        Note: it can contain also only 2 polarization, in this case, the list is still of P=3, but one element is None
    scs_axis_sr_s: np.ndarray
        slant range time axis of each scs data in scs_pol_list [s]
    scs_axis_az_s: np.ndarray
        azimuth time axis of each scs data in scs_pol_list[s]
    denoising_pol_list: List[List[np.ndarray]]
        Denoising LUT
        list with P=3 polarizations (in the order HH, XP, VV),
        each containing a list with M denoising matrices, each releated to an acquisition
        each of dimensions [N_az_lut x N_rg_lut]
    sigma_nought_list: List[np.ndarray]
        sigmaNought LUT
        list with M sigma nought, each releated to an acquisition
        each of dimensions [N_az_lut x N_rg_lut]
    terrain_slope_rad: np.ndarray
        Terrain slope in [rad], of reference acquisition
        of dimensions [N_az_lut x N_rg_lut]
    incidence_angle_rad: np.ndarray
        Incidence angle in [rad], of reference acquisition.
        Is the incidence angle on inflated ellipsoid,
        so to be corrected with slope in this code
        Dimensions [N_az_lut x N_rg_lut]
    vertical_wavenumber_list: List[np.ndarray]
        list of M vertical wavenumbers
        the one corresponding to primary image index should be all zeros by definition
        each of dimensions [N_az_lut x N_rg_lut]
    lut_axis_sr_s: np.ndarray
        Slant range axis valid for all the above luts
        (denoising, sigma nought, terrain slope, incidence angle and vertical wavenumbers)
        of dimensions [N_rg_lut,]
    lut_axis_az_s: np.ndarray
        Azimuth axis valid for all the above luts
        (denoising, sigma nought, terrain slope, incidence angle and vertical wavenumbers)
        of dimensions [N_az_lut,]
    b_rg: float
        L1c range bandwidth [Hz]
    b_az: float
        L1c azimuth bandwidth [Hz]
    average_az_velocity: float
        Average azimuth velocity [m/s]
    snr_decorr_compensation_flag: bool
        Flag to enable SNR decorrelation compensation
    product_resolution: float
        Value in [m] to be used as the resolution on ground range map
        and also to perform the coherence averaging in radar coordinates
    upsampling_factor: int
        Upsampling factor for covariance, in azimuth and range directions
    vertical_wavenumber_valid_values_limits: MinMaxType,
        min and max values of valid vertical wavenumbers, values outside will be masked out
    pol_in_sarground_phase_correction_flag: bool,
        Flag to enable the PolInSAR Ground Phase correction:
        a ground phase screen phi0 is estimated for each 3-day and 6-day acquisition pair and applied to the
        coherences of the same pairs.
        If enabled, the vertical wavenumbers out of limits are discarded at the end of the function,
        so that they are intact when phi0 is estimated
    spectral_decorr_compensation_flag: bool,
        Flag to apply the spectral decorrelation compensation to the computed phase screens
        (used only if pol_in_sarground_phase_correction_flag = True)
    coherence_estimation_resolution_factor: int,
        Resolution factor for the coherence estimation: coherence is estimated at productResolution/coherenceEstimationResolutionFactor meters.

    Returns
    -------
    coherence_for_baseline_combinations: np.ndarray
        Computed coherence for each baseline combination; details:
        from the whole Multi Baseline Multi Polarimetric coherence matrixm of dimensions
        [(PxM) x (PxM) x N_az x N_rg], this output contains only the sub polarimetric PxP matrices
        corresponding to the baselines combinations.
        Baselines combinations are C=3 in the nominal case of M=3: 01, 02, 12
        Baselines combination is C=1 in the contingency case of M=2: 01
        The output dimension is: [ P x P x C x N_az_coherence x N_rg_coherence]
    vertical_wavenumber_list: List[np.ndarray]
        M vertical Wavenumbers, terrain corrected and interpolated on the choerence output grid
        Each of dimensions [N_az_coherence x N_rg_coherence]
    terrain_slope_rad
        Terrain slope [rad] interpolated on the choerence output grid;
        dimensions [N_az_coherence x N_rg_coherence]
    resolution_rg: float
        Slant range resolution [m], computed from system bandwidth
    axis_az_subsampling_indexes: np.ndarray
        Azimuth indices to be applied to the input_data_list axis of dimensions [N_az x N_rg],
        to get the decimated mpmb_covariance sampling of dimensions [Naz_subsampled x Nrg_subsampled]
    axis_rg_subsampling_indexes: np.ndarray
        Range indices to be applied to the input_data_list axis of dimensions [N_az x N_rg],
        to get the decimated mpmb_covariance sampling of dimensions [Naz_subsampled x Nrg_subsampled]
    """

    start_time = datetime.now()
    bps_logger.info("Compute coherence estimation:")
    bps_logger.info(f"    using AUX PP2 2A product resolution: {product_resolution} [m]")
    bps_logger.info(f"    using AUX PP2 2A upsampling factor: {upsampling_factor}")

    num_pols = len(scs_pol_list)
    num_imms = len(scs_pol_list[0])

    # Compute averraging windows sizes, decimation factors and number of looks
    bps_logger.info(
        f"    FH is estimated at productResolution / coherenceEstimationResolutionFactor = {product_resolution / coherence_estimation_resolution_factor} [m]"
    )
    (averaging_window_size_az, averaging_window_size_rg, _) = averaging_windows_sizes(
        b_az,
        b_rg,
        float(1 / (scs_axis_az_s[1] - scs_axis_az_s[0])),
        float(1 / (scs_axis_sr_s[1] - scs_axis_sr_s[0])),
        product_resolution / coherence_estimation_resolution_factor,  # FH is estimated at product_resolution / FACTOR
        average_az_velocity,
        np.nanmean(incidence_angle_rad),
    )

    resolution_rg = LIGHTSPEED / (2 * b_rg)

    decimation_factor_rg = int(np.ceil(averaging_window_size_rg / upsampling_factor))
    decimation_factor_az = int(np.ceil(averaging_window_size_az / upsampling_factor))

    one_sided_averaging_window_size_rg = (averaging_window_size_rg + 1) // 2
    one_sided_averaging_window_size_az = (averaging_window_size_az + 1) // 2

    # bps_logger.info(f"    averaging window applied in azimuth: {2 * one_sided_averaging_window_size_az - 1} samples")
    # bps_logger.info(f"    averaging window applied in range: {2 * one_sided_averaging_window_size_rg - 1} samples")

    bps_logger.info(f"    decimation factor used in azimuth direction: {decimation_factor_az}")
    bps_logger.info(f"    decimation factor used in range direction: {decimation_factor_rg}")

    n_az = (
        coherence_estimation_resolution_factor * averaging_window_size_az - (2 * one_sided_averaging_window_size_az - 1)
    ) / decimation_factor_az + 1
    n_rg = (
        coherence_estimation_resolution_factor * averaging_window_size_rg - (2 * one_sided_averaging_window_size_rg - 1)
    ) / decimation_factor_rg + 1
    size_az = 2 * int(np.ceil((n_az - 1) / 2)) + 1
    size_rg = 2 * int(np.ceil((n_rg - 1) / 2)) + 1
    size_uniform_filter = min(size_az, size_rg)

    # prepare sparse matriced for the MPMB covariance estimation
    (
        fa_normalized,
        axis_az_subsampling_indexes,
        fr_normalized_transposed,
        axis_rg_subsampling_indexes,
    ) = build_filtering_sparse_matrices(
        scs_pol_list[0][0].shape[0],  # azimuth shape
        scs_pol_list[0][0].shape[1],  # slant range shape
        averaging_window_size_rg,
        decimation_factor_rg,
        averaging_window_size_az,
        decimation_factor_az,
    )
    num_az_subsampled = axis_az_subsampling_indexes.size
    num_rg_subsampled = axis_rg_subsampling_indexes.size

    # Polarimetric-interferometric covariance estimation
    # note that Input to mpmb_covariance_estimation should be a list of pols containing a list of acq
    mpmb_covariance = mpmb_covariance_estimation(
        scs_pol_list,
        fa_normalized,
        num_az_subsampled,
        fr_normalized_transposed,
        num_rg_subsampled,
    )

    # Shuffle is to pass
    # from multi polarimetric - multi baseline, to multi baseline - multi polarimetric
    mbmp_covariance = _mpmb_shuffle(
        mpmb_covariance,
        mpmb_covariance.shape[2],
        mpmb_covariance.shape[3],
        num_pols,
        num_imms,
    )

    # Normalizing covariance matrix
    bps_logger.info("    normalization, covariance to correlation")
    mbmp_coherence, mbmp_coherence_diag = covariance_4d_to_correlation_4d(mbmp_covariance)

    # Note after update algorithm: the order of the following steps is changed, because the phi0 screens need the vertical
    # wavenumbers (intact, and on the coherence grid) and must be applied before the SNR decorrelation compensation:
    #   1. vertical wavenumbers terrain correction and, without phi0 correction, discarding of the vertical wavenumbers out of limits
    #   2. preliminary interpolation of the LUTs on the coherence grid
    #   3. estimation of the phi0 screens (only with phi0 correction)
    #   4. coherence of the baseline combinations, application of the phi0 screens (only with phi0 correction)
    #   5. SNR decorrelation compensation
    #   6. discarding of the vertical wavenumbers out of limits (only with phi0 correction)

    # Vertical wavenumbers terrain correction
    bps_logger.info("    vertical wavenumbers terrain correction")
    if not incidence_angle_rad.shape == vertical_wavenumber_list[0].shape:
        raise ValueError("    vertical wavenumbers and incidence angle LUTs are not on the same grid")

    for idx_acq, wavenumber_curr in enumerate(vertical_wavenumber_list):
        vertical_wavenumber_list[idx_acq] = (
            wavenumber_curr * np.sin(incidence_angle_rad) / np.sin(incidence_angle_rad - terrain_slope_rad)
        )

    # WithOUT the PolInSAR Ground Screens correction, the vertical wavenumbers not valud values are discarded here,
    # If pol_in_sarground_phase_correction_flag, didcarding is done after phi0 estimation
    if not pol_in_sarground_phase_correction_flag:
        _discard_out_of_range_wavenumbers(vertical_wavenumber_list, vertical_wavenumber_valid_values_limits)

    # Preliminary LUTs interpolation
    # Preliminary interpolation: wavenumbers
    if not (
        len(axis_az_subsampling_indexes) == vertical_wavenumber_list[0].shape[0]
        and len(axis_rg_subsampling_indexes) == vertical_wavenumber_list[0].shape[1]
    ):
        bps_logger.info(
            "    preliminary interpolation to bring vertical wavenumbers onto the computed correlation grid"
        )
        vertical_wavenumber_list = parallel_reinterpolate(
            vertical_wavenumber_list,
            lut_axis_az_s,
            lut_axis_sr_s,
            scs_axis_az_s[axis_az_subsampling_indexes],
            scs_axis_sr_s[axis_rg_subsampling_indexes],
        )

    # Preliminary interpolation: reference incidence angle
    if not (
        len(axis_az_subsampling_indexes) == incidence_angle_rad.shape[0]
        and len(axis_rg_subsampling_indexes) == incidence_angle_rad.shape[1]
    ):
        bps_logger.info(
            "    preliminary interpolation to bring reference incidence angle onto the computed correlation grid"
        )
        incidence_angle_rad = parallel_reinterpolate(
            [incidence_angle_rad],  # function works with lists
            lut_axis_az_s,
            lut_axis_sr_s,
            scs_axis_az_s[axis_az_subsampling_indexes],
            scs_axis_sr_s[axis_rg_subsampling_indexes],
        )[0]  # function works with lists

    # Preliminary interpolation: reference terrain slope
    if not (
        len(axis_az_subsampling_indexes) == terrain_slope_rad.shape[0]
        and len(axis_rg_subsampling_indexes) == terrain_slope_rad.shape[1]
    ):
        bps_logger.info(
            "    preliminary interpolation to bring reference terrain slope onto the computed correlation grid"
        )
        terrain_slope_rad = parallel_reinterpolate(
            [terrain_slope_rad],  # function works with lists
            lut_axis_az_s,
            lut_axis_sr_s,
            scs_axis_az_s[axis_az_subsampling_indexes],
            scs_axis_sr_s[axis_rg_subsampling_indexes],
        )[0]  # function works with lists

    cos_terrain_corrected_incidence_angle = np.cos(incidence_angle_rad - terrain_slope_rad).astype(np.float32)

    # PolInSAR Ground Phase correction: estimate the ground phase screen phi0 of each 3-day and 6-day acquisition pair. It is done here, after the interpolation of the LUTs, because phi0 is on the coherence grid
    if pol_in_sarground_phase_correction_flag:
        phi0_list = []
        # All the acquisition pairs [i, j] at 3 and 6 days distance: phi0_list is index-aligned with this list
        acquisition_pairs_3_6_days = get_acquisition_pairs_3_6_days(num_imms)
        bps_logger.info(
            f"Estimation of PolInSAR Ground Screens for each 3 and 6 days acquisition pairs {acquisition_pairs_3_6_days}"
        )
        if spectral_decorr_compensation_flag:
            bps_logger.info(
                "    Applying spectral decorrelation compensation, to PolInSAR Ground Screens, as from AUX PP2 2A configuration"
            )
        hh_idx, xp_idx, vv_idx = 0, 1, 2  # order of the polarizations in scs_pol_list
        for i, j in acquisition_pairs_3_6_days:
            bps_logger.info(f"    Estimation Ground Screens for pair {[i, j]}")

            kz_ij = vertical_wavenumber_list[i] - vertical_wavenumber_list[j]
            rg_deco = (
                range_decorrelation_factor_computation(kz_ij, resolution_rg, cos_terrain_corrected_incidence_angle)
                if spectral_decorr_compensation_flag
                else None
            )

            phi0_list.append(
                estimate_polinsar_rg_decor_phi0_from_slc_pair(
                    scs_pol_list[hh_idx][i],  # slc1_hh,
                    scs_pol_list[xp_idx][i],  # slc1_xp,
                    scs_pol_list[vv_idx][i],  # slc1_vv,
                    scs_pol_list[hh_idx][j],  # slc2_hh,
                    scs_pol_list[xp_idx][j],  # slc2_xp,
                    scs_pol_list[vv_idx][j],  # slc2_vv,
                    kz_ij,
                    rg_decor=rg_deco,
                    fa_normalized=fa_normalized,
                    fr_normalized_transposed=fr_normalized_transposed,
                    num_az_subsampled=num_az_subsampled,
                    num_rg_subsampled=num_rg_subsampled,
                )[0],  # append only phi0 output
            )

        # Debug plots
        # from bps.l2a_processor.fh._debug.new_algo_debug_plots import save_phi0_screens
        # save_phi0_screens(phi0_list, acquisition_pairs_3_6_days, save_dir)

    # From current 9x9 coherence matrix,
    # get the three 3x3 entries down the diagonal,
    # one for each baseline combination, in the order 01,02,12
    coherence_for_baseline_combinations = extract_coherence_for_baseline_combinations(mbmp_coherence, num_imms)

    #  PolInSAR ground phase correction: rotate the coherences of the 3-day and 6-day pairs by phi0
    # (the other, not used baseline combinations are left unchanged).
    if pol_in_sarground_phase_correction_flag:
        bps_logger.info(
            f"Apply PolInSAR Ground Screens for each 3 and 6 days acquisition pairs {acquisition_pairs_3_6_days}"
        )
        matrix_indices = get_baseline_matrix_indices(num_imms, acquisition_pairs_3_6_days)
        target_shape = coherence_for_baseline_combinations.shape[-2:]  # Only (N_az, N_rg), not all 4 dims
        for phi0_idx, matrix_idx in enumerate(matrix_indices):
            bps_logger.info(f"    Apply PolInSAR Ground Screens {phi0_idx}, matrix idx {matrix_idx}")
            phi0_ij = phi0_list[phi0_idx]
            if phi0_ij.shape != target_shape:
                raise ValueError(f"phi0 screen {phi0_ij.shape} and coherence {target_shape} are not on the same grid")

            # Rotation tested correctly with the minus sign. The pixels without phi0 (NaN) are set to zero
            rotated = coherence_for_baseline_combinations[:, :, matrix_idx, :, :] * np.exp(-1j * phi0_ij)
            rotated[~np.isfinite(rotated)] = 0
            coherence_for_baseline_combinations[:, :, matrix_idx, :, :] = clip_coherence_modulus(rotated)

    # SNR decorrelation compensation, after the phi0 correction
    if snr_decorr_compensation_flag:
        bps_logger.info("    applying SNR decorrelation compensation, as from AUX PP2 2A configuration")
        coherence_for_baseline_combinations = snr_decorrelation_compensation(
            coherence_for_baseline_combinations,
            mbmp_coherence_diag,
            scs_axis_az_s[axis_az_subsampling_indexes],
            scs_axis_sr_s[axis_rg_subsampling_indexes],
            denoising_pol_list,
            sigma_nought_list,
            lut_axis_az_s,
            lut_axis_sr_s,
        )
    else:
        bps_logger.info("    SNR decorrelation compensation disabled, as from AUX PP2 2A configuration")

    # With the PolInSAR Ground Screens correction, the vertical wavenumbers must be intact until phi0 has been estimated and applied,
    # so the discarding of the ones out of limits is done here; without the phi0 correction it is done above
    if pol_in_sarground_phase_correction_flag:
        _discard_out_of_range_wavenumbers(vertical_wavenumber_list, vertical_wavenumber_valid_values_limits)

    bps_logger.info(
        f"    final coherence dimensions: azimuth {coherence_for_baseline_combinations.shape[3]} pixels, range {coherence_for_baseline_combinations.shape[4]} pixels"
    )
    stop_time = datetime.now()
    elapsed_time = (stop_time - start_time).total_seconds()
    bps_logger.info(f"Coherence estimation processing time: {elapsed_time:2.1f} s")
    return (
        coherence_for_baseline_combinations,
        vertical_wavenumber_list,
        terrain_slope_rad,
        cos_terrain_corrected_incidence_angle,
        resolution_rg,
        axis_az_subsampling_indexes,
        axis_rg_subsampling_indexes,
        size_uniform_filter,
    )


def covariance_4d_to_correlation_4d(
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    It normalizes each element of the 4-D Multi-Polarimetric Multi-Baseline
    (or  Multi-Baseline Multi-Polarimetric)
    with respect to the corresponding diagonal terms.

    Parameters
    ----------
    covariance: np.ndarray
    [(PxM) x (PxM) x N_az x N_rg] covariance matrices
        P,number of polarizations
        M, number of acquisitions

    Returns
    -------
    correlation: np.ndarray
        [(PxM) x (PxM) x N_az x N_rg] normalized covariance matrices
    covariance_diagonal: np.ndarray
        N_az x N_rg x (PxM))] diagonal entries of input covariance
    """

    # Compute the mask to extract diagonal from matrix:
    _, p_x_m, num_az, num_rg = covariance.shape
    diag_mask = np.tile((np.eye(p_x_m).reshape(p_x_m, p_x_m, 1, 1)) > 0, [1, 1, num_az, num_rg])

    # Normalization factor computed from the covariance diagonal
    normalization_factor = covariance[diag_mask]
    normalization_factor = 1 / np.sqrt(normalization_factor + np.spacing(1))
    normalization_factor = normalization_factor.reshape((p_x_m, 1, num_az, num_rg)) * normalization_factor.reshape(
        (1, p_x_m, num_az, num_rg)
    )

    # Normalization of the covariance to get coherence
    coherence = normalization_factor * covariance

    # Set complex coherence with absolute value larger than 1 to exactly one, phase is also set to zero
    coherence[np.abs(coherence) > 1] = 1.0 + 0.0j
    # Set complex coherence to zero where it is not a value
    coherence[np.isnan(coherence)] = 0.0 + 0.0j

    # the function returns also the reshaped covariance diagonal, also moveaxis to get:
    # N_az x N_rg x (MxP))]
    #     It is from Multi Baseline - Multi Polarimetric coherence, so
    #     for each azimuth and range, the diagonal is ordered as (case of P=3, M=3)
    #     [M0_P0, M0_P1, M0_P2, M1_P0, M1_P1, M1_P2, M2_P0, M2_P1, M2_P2]
    covariance_diagonal = np.moveaxis(covariance[diag_mask].reshape((p_x_m, num_az, num_rg)), [1, 2, 0], [0, 1, 2])

    return coherence, covariance_diagonal


def _mpmb_shuffle(mpmb_coherence: np.ndarray, n_az: int, n_rg: int, num_pols: int, num_imms: int) -> np.ndarray:
    """
    Internal function to convert an input matrix
    from Multi Polarimetric - Multi Baseline,
        where the matrix is a P x P where each element is a sub matrix M x M
    to Multi Baseline - Multi polarimetric,
        where the matrix is a M x M where each element is a sub matrix P x P
    Note: diagonal is not shuffled in this function,
    it is shuffled after in covariance_4d_to_correlation_4d
    """
    mbmp_coherence = np.zeros((num_pols * num_imms, num_pols * num_imms, n_az, n_rg), dtype=np.complex64)
    r = mpmb_coherence.shape[0]
    II = np.eye(r)  # Identity matrix
    SS = II * 0
    for i in range(num_imms):
        SS[i * num_pols : num_pols + i * num_pols, :] = II[i:r:num_imms, :]

    for idx_az in range(n_az):
        for idx_rg in range(n_rg):
            mbmp_coherence[:, :, idx_az, idx_rg] = SS @ mpmb_coherence[:, :, idx_az, idx_rg] @ SS.T

    return mbmp_coherence


def extract_coherence_for_baseline_combinations(mbmp_coherence: np.ndarray, num_imms: int) -> np.ndarray:
    """
    From current (MxP)x(MxP) coherence matrix,
    get the three PxP entries down the diagonal,
    one for each baseline combination, in the order 01,02,12

    Parameters
    ----------
    mbmp_coherence:
        Multi Baseline - Multi Polarimetric
        whole coherence matrix of dimensions [(M x P)x(M x P) x N_az x N_rg]
        It is an MxM matrix, where each element is a PxP sub matrix
    num_imms: int
        Number of images in the input matrix (it is "M")

    Returns
    ------
    coherence_for_baseline_combinations
        [PxP x N x N_az x N_rg]
        Where
        P, number of polarizations
        N number of baselines combinations:
            the ordering of combinations is
            N = 0 -> Baselines 0-1
            N = 1 -> Baselines 0-2 (present only if num_imms = 3)
            N = 2 -> Baselines 1-2 (present only if num_imms = 3)
    """

    num_pols = int(mbmp_coherence.shape[0] / num_imms)
    num_baselines_combinations = int((num_imms * (num_imms - 1)) / 2)
    num_az_subsampling_indexes = mbmp_coherence.shape[2]
    num_rg_subsampling_indexes = mbmp_coherence.shape[3]

    coherence_for_baseline_combinations = np.zeros(
        (
            num_pols,
            num_pols,
            num_baselines_combinations,
            num_az_subsampling_indexes,
            num_rg_subsampling_indexes,
        ),
        dtype=np.complex64,
    )

    idx_baseline_combination = 0
    for idx_imm_n in range(num_imms - 1):
        for idx_imm_m in np.arange(idx_imm_n + 1, num_imms):
            coherence_for_baseline_combinations[
                :,
                :,
                idx_baseline_combination,
                :,
                :,
            ] = mbmp_coherence[
                idx_imm_n * num_pols : num_pols + idx_imm_n * num_pols,
                idx_imm_m * num_pols : num_pols + idx_imm_m * num_pols,
                :,
                :,
            ]
            idx_baseline_combination += 1

    return coherence_for_baseline_combinations


def snr_decorrelation_compensation(
    coherence_for_baseline_combinations: np.ndarray,
    mbmp_coherence_diag: np.ndarray,
    coherence_axis_az_s: np.ndarray,
    coherence_axis_sr_s: np.ndarray,
    denoising_pol_list: list[list[np.ndarray]],
    sigma_nought_list: list[np.ndarray],
    lut_axis_az_s: np.ndarray,
    lut_axis_sr_s: np.ndarray,
) -> np.ndarray:
    """
    SNR decorrelation compensation

    Parameters
    ----------
    coherence_for_baseline_combinations: np.ndarray
        [PxP x N x N_az x N_rg]
        Where
        P, number of polarizations
        N number of baselines combinations:
            the ordering of combinations is
            N = 0 -> Baselines 0-1
            N = 1 -> Baselines 0-2 (present only if num_imms = 3)
            N = 2 -> Baselines 1-2 (present only if num_imms = 3)
    mbmp_coherence_diag: np.ndarray,
        N_az x N_rg x (MxP))] diagonal entries of input covariance
        It is from Multi Baseline - Multi Polarimetric coherence, so
            for each azimuth and range, the diagonal is ordered as (case of P=3, M=3)
            [M0_P0, M0_P1, M0_P2, M1_P0, M1_P1, M1_P2, M2_P0, M2_P1, M2_P2]
    coherence_axis_az_s: np.ndarray,
        Azimuth axis of the input coherence [s] (subsampled axis of the input SCS data one)
    coherence_axis_sr_s: np.ndarray,
        Slant range axis of the input coherence [s] (subsampled axis of the input SCS data one)
    denoising_pol_list: List[List[np.ndarray]]:
        List denoising LUT for each P polarization,
        each containing a sub list with M elements, one for each acquisitions
    sigma_nought_list: List[np.ndarray],
        Sigma nought LUT list, M elements, one for each acquisition
    lut_axis_az_s: np.ndarray,
        Azimuth axis for each of the above Luts, denoising and sigma nought [s]
    lut_axis_sr_s: np.ndarray,
        Slant range axis for each of the above Luts, denoising and sigma nought [s]

    Returns
    -------
    coherence_for_baseline_combinations: np.ndarray
    SNR compensated coherence_for_baseline_combinations
    """

    num_pols = len(denoising_pol_list)
    num_imms = len(denoising_pol_list[0])
    num_az_coherence = coherence_for_baseline_combinations.shape[3]
    num_rg_coherence = coherence_for_baseline_combinations.shape[4]

    # Preliminary interpolation: noise luts
    if not (
        num_az_coherence == denoising_pol_list[0][0].shape[0] and num_rg_coherence == denoising_pol_list[0][0].shape[1]
    ):
        bps_logger.info("    preliminary interpolation to bring denoising luts onto the computed correlation grid")
        for idx_pol, denoising_acq_list in enumerate(denoising_pol_list):
            denoising_pol_list[idx_pol] = parallel_reinterpolate(
                denoising_acq_list,
                lut_axis_az_s,
                lut_axis_sr_s,
                coherence_axis_az_s,
                coherence_axis_sr_s,
            )

        bps_logger.info("    preliminary interpolation to bring sigma nought lut onto the computed correlation grid")
        sigma_nought_list = parallel_reinterpolate(
            sigma_nought_list,
            lut_axis_az_s,
            lut_axis_sr_s,
            coherence_axis_az_s,
            coherence_axis_sr_s,
        )

    # Compute SNR matrix, for all polarizations and all acquisitions
    snr = np.zeros(
        (
            num_pols,
            num_imms,
            num_az_coherence,
            num_rg_coherence,
        ),
        dtype=type(coherence_for_baseline_combinations[0, 0, 0, 0, 0]),
    )
    # mbmp_coherence_diag contains
    # [M0_P0, M0_P1, M0_P2, M1_P0, M1_P1, M1_P2, M2_P0, M2_P1, M2_P2] # OLD, not true if M>3
    for idx_acq in range(num_imms):
        for idx_pol, denoising_acq_list in enumerate(denoising_pol_list):
            snr[idx_pol, idx_acq, :, :] = (
                mbmp_coherence_diag[:, :, idx_acq * num_pols + idx_pol] * sigma_nought_list[idx_acq]
                - denoising_acq_list[idx_acq]
            ) / denoising_acq_list[idx_acq]

    # Compute Gamma SNR, for each polarization and for each baseline combination
    # Than apply the Gamma SNR to the mbmp_coherence
    # num_baselines_combinations = int((num_imms * (num_imms - 1)) / 2)  # result is 1 or 3

    # Considering this M x M matrix (mbmp):
    #      m=0 m=1 m=2
    #      -----------
    # m=0: |0   1   2|
    # m=1: |3   4   5|
    # m=2: !6   7   8|
    # (where each number corresponds to a P x P sub matrix)
    # combination [0,1] extracts entry "1" PxP sub matrix
    # combination [0,2] extracts entry "2" PxP sub matrix
    # combination [1,2] extracts entry "5" PxP sub matrix
    # Similar explanation in case of M=2
    # baselines_combinations = [[0, 1], [0, 2], [1, 2]] if num_baselines_combinations == 3 else [[0, 1]]
    baselines_combinations = list(combinations(range(num_imms), 2))  # FIX for compatibility with M>3

    eps = 1.0e-010  # to avoid divide by zero
    for idx_pol_p in range(num_pols):
        for idx_pol_q in range(num_pols):
            for baseline_combination_idx, idx_bas_vec in enumerate(baselines_combinations):
                idx_bas_n = idx_bas_vec[0]
                idx_bas_m = idx_bas_vec[1]
                gamma_snr = 1 / (
                    np.sqrt(
                        (1 + 1 / (snr[idx_pol_p, idx_bas_n, :, :] + eps))
                        * (1 + 1 / (snr[idx_pol_q, idx_bas_m, :, :] + eps))
                    )
                )
                # apply gamma_snr to each element out of the diagonal
                coherence_for_baseline_combinations[
                    idx_pol_p,
                    idx_pol_q,
                    baseline_combination_idx,
                    :,
                    :,
                ] = (
                    coherence_for_baseline_combinations[
                        idx_pol_p,
                        idx_pol_q,
                        baseline_combination_idx,
                        :,
                        :,
                    ]
                    / gamma_snr
                )

    return coherence_for_baseline_combinations


def forest_height_inversion(
    coherence_for_baseline_combinations: np.ndarray,
    resolution_rg: float,
    vertical_wavenumbers_terrain_corrected: list[np.ndarray],
    terrain_slope_rad: np.ndarray,
    residual_decorrelation: float,
    vertical_reflectivity_default_profile: np.ndarray,
    vertical_reflectivity_option: str,
    model_inversion: str,
    normalised_height_estimation_range: MinMaxType,
    normalised_wavenumber_estimation_range: MinMaxNumType,
    ground_to_volume_ratio_range: MinMaxNumType,
    temporal_decorrelation_estimation_range: MinMaxNumType,
    spectral_decorr_compensation_flag: bool,
    cos_terrain_corrected_incidence_angle: np.ndarray,
    temp_decorr_gv_ratio: float,
    three_days_pair_vertical_wavenumber_limits: MinMaxType,
    six_days_pair_vertical_wavenumber_limits: MinMaxType,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Forest Height inversion

    Parameters
    ----------
    coherence_for_baseline_combinations: np.ndarray
        [PxP x N x N_az_coherence x N_rg_coherence]
        Where
        P, number of polarizations
        N number of baselines combinations:
            the ordering of combinations is
            N = 0 -> Baselines 0-1
            N = 1 -> Baselines 0-2 (present only if num_imms = 3)
            N = 2 -> Baselines 1-2 (present only if num_imms = 3)
    resolution_rg: float
        Slant range resolution [m], computed from system bandwidth
    vertical_wavenumbers_terrain_corrected: List[np.ndarray],
        vertical wavenumbers terrain corrected, one for each M acquisition
        already interpolated over the N_az_coherence x N_rg_coherence dimensions
    terrain_slope_rad: np.ndarray,
        Terrain slope [rad]
        already interpolated over the N_az_coherence x N_rg_coherence dimensions
    residual_decorrelation: float
        Residual non-volumetric decorrelation to be used in error model computation
    vertical_reflectivity_default_profile: np.ndarray,
        Modeled tomographic volume-only reflectivity profile normalized to unit height
    vertical_reflectivity_option: str
        Not used in this software version.
        Specify which vertical reflectivity profile to use: default modelled profile
        or tomographic profile (out of BPS scope)
    model_inversion: str
        Model inversion algorithm to be used among single or dual baseline
    normalised_height_estimation_range: MinMaxType
        Range of normalized height values where the canopy height estimation process has to be performed
    normalised_wavenumber_estimation_range: MinMaxNumType,
        Range of normalized wavenumbers values where the canopy height estimation process has to be performed:
        Num to set sensitivity of 1 [m] for smaller k_z value of 0.05 [1/m]
    ground_to_volume_ratio_range: MinMaxNumType,
        Range of ground to volume ratio values to be used as valid ones [dB]
    temporal_decorrelation_estimation_range: MinMaxNumType,
        Range of temporal decorrelation values to be used as valid ones
        FH estimates lower this limit [m] are discarded and set to no data value
    spectral_decorr_compensation_flag: bool
        Flag to enable range spectral decorrelation
    cos_terrain_corrected_incidence_angle: np.array
        Cosine of the reference image terrain corrected incidence angle [rad],
        used if spectral_decorr_compensation_flag = True
    temp_decorr_gv_ratio: float
        Ratio of temporal decorrelation between ground and volume (0.0 means no temporal decorrelation for ground,
        while 1.0 means ground and volume are equally impacted by temporal decorrelation)
    three_days_pair_vertical_wavenumber_limits: MinMaxType
        Limits [rad/m] of the absolute value of the difference between the vertical wavenumbers of the
        two acquisitions of a pair, for the pairs with 3 days of temporal baseline.
        Pairs outside these limits (both excluded) are not valid candidates for the 3 days coherence selection
    six_days_pair_vertical_wavenumber_limits: MinMaxType
        Limits [rad/m] of the absolute value of the difference between the vertical wavenumbers of the
        two acquisitions of a pair, for the pairs with 6 days of temporal baseline.
        Pairs outside these limits (both excluded) are not valid candidates for the 6 days coherence selection
    Returns
    -------
    forest_height: np.ndarray
        Estimated forest height [m], of dimensions [N_az_coherence, N_rg_coherence]
    forest_height_quality: np.ndarray
        Forest height quality, of dimensions [N_az_coherence, N_rg_coherence]
    """

    bps_logger.info("Compute Forest Height inversion:")
    start_time = datetime.now()

    # check model_inversion:
    if model_inversion == "dual" and len(vertical_wavenumbers_terrain_corrected) == 2:
        bps_logger.warning(
            "    AUX PP2 2A model inversion set to dual baseline, but input L1c contains only one baseline (two acquisitions)"
        )
        bps_logger.warning("    setting model inversion to single baseline")
        model_inversion = "single"

    else:
        bps_logger.info(f"    using AUX PP2 2A model inversion {model_inversion} baseline")

    bps_logger.info(f"    using AUX PP2 2A residual decorrelation: {residual_decorrelation}")
    bps_logger.info(f"    using AUX PP2 2A temporal decorrelation ground to volume ratio: {temp_decorr_gv_ratio}")
    # calculation of the LUT
    # vertical_reflectivity_option still TBD
    (
        lut_kh_mu_temp,
        lut_kh_axis,
        _,
        _,
        lut_kh_mu,
        lut_kh,
    ) = compute_lut_kh_mu_tempdec(
        vertical_reflectivity_default_profile,
        normalised_wavenumber_estimation_range,
        ground_to_volume_ratio_range,
        normalised_height_estimation_range,
        temporal_decorrelation_estimation_range,
        temp_decorr_gv_ratio,
    )

    # Biases is a vector containing all the possible quality indexes for each kh value
    sign_real = np.sign(1 - np.real(lut_kh_mu[:, 0]))
    sign_real[sign_real == 0] = 1
    sign_imag = np.sign(np.imag(lut_kh_mu[:, 0]))
    sign_imag[sign_imag == 0] = 1
    lut_kh_arctan = (
        sign_real
        * sign_imag
        * np.arctan2(
            np.abs(1 - np.real(lut_kh_mu[:, 0])),
            np.abs(np.imag(lut_kh_mu[:, 0])),
        )
    )

    biases = compute_biases(
        lut_kh_arctan,
        lut_kh_axis,
        lut_kh,
        residual_decorrelation,
    )

    # Modified from the original algorithm, to be generic for any number of acquisitions M: a baseline for each
    # combination of two acquisitions, in the order of itertools.combinations(range(M), 2)
    num_imms = len(vertical_wavenumbers_terrain_corrected)
    vertical_wavenumbers_stacked = np.stack(
        [
            vertical_wavenumbers_terrain_corrected[i] - vertical_wavenumbers_terrain_corrected[j]
            for i, j in combinations(range(num_imms), 2)
        ],
        axis=0,
    )

    # no data values mask, to skip computations where not needed
    nan_mask = np.logical_or(
        np.any(np.isnan(vertical_wavenumbers_stacked), axis=0),
        np.any(np.isnan(coherence_for_baseline_combinations), axis=(0, 1, 2)),
    )

    # Polarimetric optimization (3.12)
    # from  [PxP x N x N_az_coherence x N_rg_coherence] to  [N x N_az_coherence x N_rg_coherence]
    optimized_coherence_mat = polarimetric_optimization(coherence_for_baseline_combinations)

    # With the new dual baseline selection the compensation is applied after the selection (see below), only on the
    # selected baselines; in single baseline it is applied here, on all
    if model_inversion == "single":
        # Range decorrelation compensation (not for error model computation) (3.8)
        if spectral_decorr_compensation_flag:
            bps_logger.info("    applying spectral decorrelation compensation, as from AUX PP2 2A configuration")
            optimized_coherence_mat = range_decorrelation_compensation(
                optimized_coherence_mat,
                range_decorrelation_factor_computation(
                    vertical_wavenumbers_stacked,
                    resolution_rg,
                    cos_terrain_corrected_incidence_angle,
                ),  # now is a function, valid for new and origina, algorithms
            )
        else:
            bps_logger.info("    spectral decorrelation compensation disabled, as from AUX PP2 2A configuration")

    # Remove values of coherences larger than 1
    optimized_coherence_abs = np.abs(optimized_coherence_mat)
    optimized_coherence_mat = np.where(
        optimized_coherence_abs > 1.0,
        optimized_coherence_mat / optimized_coherence_abs,
        optimized_coherence_mat,
    )

    if model_inversion == "dual":
        # Updated algorithm: family-based dual baseline selection. For each pixel, the best coherence of the 3-day
        # family and of the 6-day family are selected, among the baselines with valid |kz|; the pixels that do not
        # satisfy the requirements of the fit are not inverted (see select_dual_baseline_coherences)
        (
            coherence_kz_min_mat,
            coherence_kz_max_mat,
            vertical_wavenumber_min_mat,
            vertical_wavenumber_max_mat,
            _,  # pairs selected in each pixel: logged and plotted inside select_dual_baseline_coherences
        ) = select_dual_baseline_coherences(
            optimized_coherence_mat,
            vertical_wavenumbers_stacked,
            num_imms,
            kz_limits_3day=(
                three_days_pair_vertical_wavenumber_limits.min,
                three_days_pair_vertical_wavenumber_limits.max,
            ),
            kz_limits_6day=(
                six_days_pair_vertical_wavenumber_limits.min,
                six_days_pair_vertical_wavenumber_limits.max,
            ),
            use_kz_mask=True,
        )

        # Range decorrelation compensation (not for error model computation) (3.8)
        if spectral_decorr_compensation_flag:
            bps_logger.info("    applying spectral decorrelation compensation, as from AUX PP2 2A configuration")
            coherence_kz_min_mat = range_decorrelation_compensation(
                coherence_kz_min_mat,
                range_decorrelation_factor_computation(
                    vertical_wavenumber_min_mat,
                    resolution_rg,
                    cos_terrain_corrected_incidence_angle,
                ),  # factor of the selected baseline: its own kz, not the stack of all the baselines
            )
            coherence_kz_max_mat = range_decorrelation_compensation(
                coherence_kz_max_mat,
                range_decorrelation_factor_computation(
                    vertical_wavenumber_max_mat,
                    resolution_rg,
                    cos_terrain_corrected_incidence_angle,
                ),  # factor of the selected baseline: its own kz, not the stack of all the baselines
            )

            # Remove values of coherences larger than 1
            coherence_kz_min_mat_abs = np.abs(coherence_kz_min_mat)
            coherence_kz_min_mat = np.where(
                coherence_kz_min_mat_abs > 1.0,
                coherence_kz_min_mat / coherence_kz_min_mat_abs,
                coherence_kz_min_mat,
            )
            coherence_kz_max_mat_abs = np.abs(coherence_kz_max_mat)
            coherence_kz_max_mat = np.where(
                coherence_kz_max_mat_abs > 1.0,
                coherence_kz_max_mat / coherence_kz_max_mat_abs,
                coherence_kz_max_mat,
            )

        else:
            bps_logger.info("    spectral decorrelation compensation disabled, as from AUX PP2 2A configuration")

        # The selection already skips NaN coherences/wavenumbers pair by pair: a NaN in one baseline
        # must not discard the pixel. Pixels without a valid pair in a family are masked below (kz == 0)
        nan_mask = np.zeros_like(nan_mask)

        # New, update nan_mask considering also vertical_wavenumber_min_mat and vertical_wavenumber_max_mat
        nan_mask = nan_mask | (vertical_wavenumber_min_mat == 0) | (vertical_wavenumber_max_mat == 0)

        # ratio between wavenumbers
        wavenumbers_ratio_mat = vertical_wavenumber_min_mat / vertical_wavenumber_max_mat
        # put no data values to nan here, to avoid carring the no data mask
        wavenumbers_ratio_mat[nan_mask] = np.nan

        # Debug plots
        # from bps.l2a_processor.fh._debug.new_algo_debug_plots import plot_wavenumbers_ratio_mat
        # plot_wavenumbers_ratio_mat(wavenumbers_ratio_mat, save_dir)

        # find minimum position for each range, azimuth pixel
        min_pos_mat = np.zeros(wavenumbers_ratio_mat.shape, dtype=np.uint8)
        find_minimums(
            min_pos_mat,
            lut_kh_mu_temp,
            wavenumbers_ratio_mat,
            coherence_kz_min_mat,
            coherence_kz_max_mat,
        )

        forest_height_quality = biases[min_pos_mat]

        kh_mat = lut_kh_axis[min_pos_mat]
        forest_height = kh_mat / np.abs(vertical_wavenumber_max_mat)

        # new, mask also final estimation
        forest_height[nan_mask] = np.nan
        forest_height_quality[nan_mask] = np.nan

    elif model_inversion == "single":
        height_mat = np.zeros(vertical_wavenumbers_stacked.shape, dtype=np.float32)
        quality_mat = np.zeros(vertical_wavenumbers_stacked.shape, dtype=np.float32)
        for idx_baseline in range(vertical_wavenumbers_stacked.shape[0]):
            coh = optimized_coherence_mat[idx_baseline, :, :]

            sign_real = np.sign(1 - np.real(coh))
            sign_real[sign_real == 0] = 1
            sign_imag = np.sign(np.imag(coh))
            sign_imag[sign_imag == 0] = 1
            arctangens_mat = sign_real * sign_imag * np.arctan2(np.abs(1 - np.real(coh)), np.abs(np.imag(coh)))

            (
                height_mat[idx_baseline, :, :],
                quality_mat[idx_baseline, :, :],
            ) = height_estimation_single_bas(
                vertical_wavenumbers_stacked[idx_baseline, :, :],
                arctangens_mat,
                lut_kh_arctan,
                lut_kh_axis,
                nan_mask,
                biases,
            )

        forest_height = np.nansum(1 / (0.01 + quality_mat) * height_mat, axis=0) / np.nansum(
            1 / (0.01 + quality_mat), axis=0
        )
        forest_height_quality = np.nansum(1 / (0.01 + quality_mat) * quality_mat, axis=0) / np.nansum(
            1 / (0.01 + quality_mat), axis=0
        )

    bps_logger.info("    applying terrain slopes correction")
    forest_height = forest_height / np.cos(terrain_slope_rad)

    stop_time = datetime.now()
    elapsed_time = (stop_time - start_time).total_seconds()
    bps_logger.info(f"Forest height inversion processing time: {elapsed_time:2.1f} s")

    # Debug plots
    # np.save(save_dir.joinpath("bps_fh_slant_range.npy"), forest_height)

    return forest_height, forest_height_quality


def compute_biases(
    lut_kh_arctan: np.ndarray,
    lut_kh_axis: np.ndarray,
    lut_kh: np.ndarray,
    residual_decorrelation: float,
) -> np.ndarray:
    """
    Calculate profile dependent paramteter biases vector
    It is the quality index, computed for each possible normalized wavenumber ("kh") value

    Parameters
    ----------
    lut_kh_arctan: np.ndarray,
        arctan of the look-up table of complex coherences for the normalized wavenumbers values ("kh")
        (its the first column of the whole "kh_mu_tempdecorr" matrix, see compute_lut_kh_mu_tempdec)
    lut_kh_axis: np.ndarray,
        Lut normalized wavenumbers axis
    lut_kh:
        Lut 1D where ground_to_volume_ratio_range = 0 and  temporal_decorrelation_estimation_range = 1
    residual_decorrelation: float
        Residual non-volumetric decorrelation to be used in error model computation

    Returns
    -------
    biases: np.ndarray
        vector of biases, in percentage (all possible modelled height quality indices),
        for each value of modelled normalized wavenumbers
    """

    # error model paramters calculation
    height_inverted = error_model_kzh(
        lut_kh_arctan,
        lut_kh_axis,
        lut_kh,
        residual_decorrelation,
    )

    # biases vector for every kz*H value in percenantage
    # lut_kh_axis is the real height
    biases = np.abs(height_inverted.astype(np.float64) - lut_kh_axis) / lut_kh_axis * 100
    # Biases is a percentage, max values greater than 100 are here saturated.
    biases[biases > 100.0] = 100.0

    return biases


def error_model_kzh(
    lut_kh_arctan: np.ndarray,
    lut_kh_axis: np.ndarray,
    lut_kh: np.ndarray,
    residual_decorrelation: float,
) -> np.ndarray:
    """
    Error model computation, from single baseline aproach

    Parameters
    ----------
    lut_kh_arctan: np.ndarray,
        arctan of the look-up table of complex coherences for the normalized wavenumbers values ("kh")
        (its the first column of the whole "kh_mu_tempdecorr" matrix, see compute_lut_kh_mu_tempdec)
    lut_kh_axis: np.ndarray,
        Lut normalized wavenumbers axis
    lut_kh:
        Lut 1D where ground_to_volume_ratio_range = 0 and  temporal_decorrelation_estimation_range = 1
    residual_decorrelation: float
        Residual non-volumetric decorrelation to be used in error model computation

    Returns
    -------
    height_inverted: np.ndarray
        vector of estimated heights over KzH values, assuming decorrelation
    """

    height_inverted = np.zeros(lut_kh_arctan.shape)
    for idx_kh, lut_kh_value in enumerate(lut_kh_axis):
        optimized_coherence = lut_kh[idx_kh] * residual_decorrelation

        sign_real = np.sign(1 - np.real(optimized_coherence)) if np.abs(1 - np.real(optimized_coherence)) > 0 else 1
        sign_imag = np.sign(np.imag(optimized_coherence)) if np.abs(np.imag(optimized_coherence)) > 0 else 1
        arctangens = (
            sign_real
            * sign_imag
            * np.arctan2(
                np.abs(1 - np.real(optimized_coherence)),
                np.abs(np.imag(optimized_coherence)),
            )
        )

        # calcluating result for the given decorrelation level
        (
            height_inverted[idx_kh],
            _,
        ) = _height_estimation_single_bas_core(
            arctangens,
            lut_kh_arctan,
            lut_kh_axis,
        )

    return height_inverted


def compute_lut_kh_mu_tempdec(
    profile: np.ndarray,
    normalised_wavenumber_estimation_range: MinMaxNumType,
    ground_to_volume_ratio_range: MinMaxNumType,
    normalised_height_estimation_range: MinMaxType,
    temporal_decorrelation_estimation_range: MinMaxNumType,
    temp_decorr_gv_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 3 dimensions look-up table of complex coherences for each of the values of Kz*H and Mu for the given profile
    containing forward modelled complex coherence for the given profile and for each value of:
        normalized vertical wavenumber k_h=k_z*z,
        scalar temporal decorrelation Î³_TempV (ancillary parameter)
        ground-to-volume ratio m (ancillary parameter converted between decibels and a linear scale).


    Parameters
    ----------
    profile: np.ndarray
        volume-only tomographic reflectivity profile of "N" samples
    ground_to_volume_ratio_range: MinMaxNumType,
        Range of ground to volume ratio values to be used as valid ones [dB]
    normalised_wavenumber_estimation_range: MinMaxNumType,
        Range of normalized wavenumbers values where the canopy height estimation process has to be performed:
        Num to set sensitivity of 1 [m] for smaller k_z value of 0.05 [1/m]
    normalised_height_estimation_range: MinMaxType
        Range of normalized height values where the canopy height estimation process has to be performed
    temporal_decorrelation_estimation_range: MinMaxNumType,
        Range of temporal decorrelation values to be used as valid ones


    Returns
    -------
    lut_kh_mu_temp: np.ndarray
        Look.up table, of dimensions
        [ num_normalized_wavenumbars x num_temporal_decorrelation_estimations x
        num_ground_to_volume_ratio]
    lut_kh_axis: np.ndarray
        Lut normalized wavenumbers axis
    lut_mu_axis: np.ndarray
        Lut ground to volume ratio axis
    lut_temp_decorr_axis: np.ndarray
        Lut temporal decorrelation axis
    lut_kh_mu: np.ndarray
        lut_kh_mu
    lut_kh:
        Lut 1D where ground_to_volume_ratio_range = 0 and  temporal_decorrelation_estimation_range = 1
    """

    bps_logger.info("    LUT of complex coherences computation, using AUX PP2 2A:")
    bps_logger.info(f"        default vertical reflectivity profile, composed of #{len(profile)} samples")
    bps_logger.info(
        f"        normalised_height_estimation_range: [{normalised_height_estimation_range.min}, {normalised_height_estimation_range.max}]"
    )
    bps_logger.info(
        f"        normalised wavenumber estimation range: [{normalised_wavenumber_estimation_range.min}, {normalised_wavenumber_estimation_range.max}]"
    )
    bps_logger.info(
        f"        ground_to_volume_ratio_range: [{ground_to_volume_ratio_range.min}, {ground_to_volume_ratio_range.max},{ground_to_volume_ratio_range.num}]"
    )
    bps_logger.info(
        f"        temporal decorrelation estimation range: [{temporal_decorrelation_estimation_range.min}, {temporal_decorrelation_estimation_range.max}, {temporal_decorrelation_estimation_range.num}]"
    )
    # parameters for LUT
    lut_kh_axis = np.linspace(
        normalised_wavenumber_estimation_range.min,
        normalised_wavenumber_estimation_range.max,
        normalised_wavenumber_estimation_range.num,
        dtype=np.float32,
    )
    if lut_kh_axis[0] == 0.0:
        lut_kh_axis[0] = np.min([1.0e-06, lut_kh_axis[1] / 2])

    # Linear sampling of LUT MU axis
    lut_mu_axis = np.linspace(
        ground_to_volume_ratio_range.min,
        ground_to_volume_ratio_range.max,
        ground_to_volume_ratio_range.num,
    )

    height_axis_n_samples = len(profile)
    lut_height_axis_norm = np.linspace(
        normalised_height_estimation_range.min,
        normalised_height_estimation_range.max,
        height_axis_n_samples,
        dtype=np.float32,
    )
    lut_temp_decorr_axis = np.linspace(
        temporal_decorrelation_estimation_range.min,
        temporal_decorrelation_estimation_range.max,
        temporal_decorrelation_estimation_range.num,
        dtype=np.float32,
    )

    lut_kh_mu_temp = np.zeros(
        (len(lut_kh_axis), len(lut_mu_axis), len(lut_temp_decorr_axis)),
        dtype=np.complex64,
    )

    for idx_kh, kh_value in enumerate(lut_kh_axis):
        # vector of complex exponentials for a given KzH
        exp_kz = np.exp(1j * kh_value * lut_height_axis_norm)
        # calculating volume only coherence
        gamma_v0 = (np.sum(exp_kz * profile)) / np.abs(np.sum(profile))

        for idx_mu, mu_value in enumerate(lut_mu_axis):
            for idx_decorr, temp_decorr_value in enumerate(lut_temp_decorr_axis):
                # volumetric coherence with ground component
                lut_kh_mu_temp[idx_kh, idx_mu, idx_decorr] = (
                    temp_decorr_value * gamma_v0 + mu_value - temp_decorr_gv_ratio * (1 - temp_decorr_value) * mu_value
                ) / (1 + mu_value)

    lut_kh_mu = np.zeros(
        (len(lut_kh_axis), len(lut_mu_axis)),
        dtype=np.complex64,
    )

    for idx_kh, kh_value in enumerate(lut_kh_axis):
        # vector of complex exponentials for a given KzH
        exp_kz = np.exp(1j * kh_value * lut_height_axis_norm)
        # calculating volume only coherence
        gamma_v0 = (np.sum(exp_kz * profile)) / np.abs(np.sum(profile))

        for idx_mu, mu_value in enumerate(lut_mu_axis):
            # volumetric coherence with ground component
            lut_kh_mu[idx_kh, idx_mu] = (gamma_v0 + mu_value) / (1 + mu_value)

    lut_kh = np.zeros(len(lut_kh_axis), dtype=np.complex64)

    for idx_kh, kh_value in enumerate(lut_kh_axis):
        # vector of complex exponentials for a given KzH
        exp_kz = np.exp(1j * kh_value * lut_height_axis_norm)
        # calculating volume only coherence
        gamma_v0 = (np.sum(exp_kz * profile)) / np.abs(np.sum(profile))
        lut_kh[idx_kh] = gamma_v0

    return (
        lut_kh_mu_temp,
        lut_kh_axis,
        lut_mu_axis,
        lut_temp_decorr_axis,
        lut_kh_mu,
        lut_kh,
    )


def height_estimation_single_bas(
    vertical_wavenumbers_curr_bas_mat: np.ndarray,
    arctangens_curr_bas_mat: np.ndarray,
    lut_kh_arctan: np.ndarray,
    lut_kh_axis: np.ndarray,
    nan_mask: np.ndarray,
    biases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    FH estimation from single baseline

    Parameters
    ----------
    vertical_wavenumbers_curr_bas_mat: np.ndarray
    arctangens_curr_bas_mat: np.ndarray
    lut_kh_arctan: np.ndarray
    lut_kh_axis: np.ndarray
    nan_mask: np.ndarray
    biases: np.ndarray

    Returns
    -------
    height_2d_mat: np.ndarray
    quality_2d_mat: np.ndarray
    """

    height_2d_mat, quality_2d_mat = _height_estimation_single_bas_core(
        arctangens_curr_bas_mat,
        lut_kh_arctan,
        lut_kh_axis,
        nan_mask,
        biases,
    )
    height_2d_mat = height_2d_mat / np.abs(vertical_wavenumbers_curr_bas_mat)

    return height_2d_mat, quality_2d_mat


def _height_estimation_single_bas_core(
    arctangens_mat: np.ndarray | float,
    lut_kh_arctan: np.ndarray,
    lut_kh_axis: np.ndarray,
    nan_mask: np.ndarray | None = None,
    biases: np.ndarray | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """
    Core of the height estimation, single baseline

    Parameters
    ----------
    vertical_wavenumbers_curr_bas_mat: np.ndarray
    arctangens_curr_bas_mat: Union[np.ndarray, float]
        Matrix in case of height estimation algorithm
        Scalar in case of fuction call during error model computation
    lut_kh_arctan: np.ndarray
    lut_kh_axis: np.ndarray
    nan_mask: Optional[np.ndarray] = None,
        Needed only when arctangens_curr_bas_mat is np.ndarray
    biases: Optional[np.ndarray] = None,
        Computed biases only on cae of ehight estimation algorithm

    Returns
    -------
    height_2d_mat: Union[np.ndarray, float]
    quality_2d_mat: Union[np.ndarray, float]
    """

    if np.isscalar(arctangens_mat):
        idx_mat = np.nanargmin(np.abs(lut_kh_arctan - arctangens_mat))
    else:
        arctangens_mat[nan_mask] = 0.0
        idx_mat = np.nanargmin(np.abs(lut_kh_arctan[:, None, None] - arctangens_mat[None, :, :]), axis=0)

    height_2d_mat = lut_kh_axis[idx_mat]
    quality_2d_mat = (
        biases[idx_mat] if biases is not None else np.nan * np.zeros(arctangens_mat.shape, dtype=np.float32)
    )

    if not np.isscalar(arctangens_mat):
        height_2d_mat[nan_mask] = np.nan
        quality_2d_mat[nan_mask] = np.nan

    return height_2d_mat, quality_2d_mat


@nb.njit(nogil=True, cache=True, parallel=True)
def find_minimums(
    min_positions: np.ndarray,
    lut_kh_mu_temp: np.ndarray,
    w_ratio_mat: np.ndarray,
    coherence_kz_min_mat: np.ndarray,
    coherence_kz_max_mat: np.ndarray,
):
    """
    min_positions: np.ndarray,
        shape [num_az, num_rg]
    lut_kh_mu_temp: np.ndarray,
        shape [num_kh, num_mu. num_temp_decorr]
    w_ratio_mat: np.ndarray,
        shape [num_az, num_rg]
    coherence_kz_min_mat: np.ndarray,
        shape [num_az, num_rg]
    coherence_kz_max_mat: np.ndarray,
        shape [num_az, num_rg]
    """
    n_az = w_ratio_mat.shape[0]
    n_rg = w_ratio_mat.shape[1]

    n0 = lut_kh_mu_temp.shape[0]
    n1 = lut_kh_mu_temp.shape[1]

    for i_az in nb.prange(n_az):
        for i_rg in range(n_rg):
            if np.isnan(w_ratio_mat[i_az, i_rg]):
                continue

            min_val = 1.0e016
            min_pos = -1

            interp_lut = lut_kh_mu_temp[(w_ratio_mat[i_az, i_rg] * np.arange(n0)).astype(np.int32), :, :]

            for idx in range(n0):
                for idy in range(n1):
                    val = (
                        np.min(np.abs(lut_kh_mu_temp[idx, idy, :] - coherence_kz_max_mat[i_az, i_rg])) ** 2
                        + np.min(np.abs(interp_lut[idx, idy, :] - coherence_kz_min_mat[i_az, i_rg])) ** 2
                    )
                    if val < min_val:
                        min_pos = idx
                        min_val = val

            min_positions[i_az, i_rg] = min_pos


def find_minimums_serial(
    min_positions: np.ndarray,
    lut_kh_mu_temp: np.ndarray,
    w_ratio_mat: np.ndarray,
    coherence_kz_min_mat: np.ndarray,
    coherence_kz_max_mat: np.ndarray,
):
    """
    min_positions: np.ndarray,
        shape [num_az, num_rg]
    lut_kh_mu_temp: np.ndarray,
        shape [num_kh, num_mu. num_temp_decorr]
    w_ratio_mat: np.ndarray,
        shape [num_az, num_rg]
    coherence_kz_min_mat: np.ndarray,
        shape [num_az, num_rg]
    coherence_kz_max_mat: np.ndarray,
        shape [num_az, num_rg]
    """
    n_az = w_ratio_mat.shape[0]
    n_rg = w_ratio_mat.shape[1]

    n0 = lut_kh_mu_temp.shape[0]
    n1 = lut_kh_mu_temp.shape[1]

    for i_az in nb.prange(n_az):
        for i_rg in range(n_rg):
            if np.isnan(w_ratio_mat[i_az, i_rg]):
                continue

            min_val = 1.0e016
            min_pos = -1

            interp_lut = lut_kh_mu_temp[(w_ratio_mat[i_az, i_rg] * np.arange(n0)).astype(np.int32), :, :]

            for idx in range(n0):
                for idy in range(n1):
                    val = (
                        np.min(np.abs(lut_kh_mu_temp[idx, idy, :] - coherence_kz_max_mat[i_az, i_rg])) ** 2
                        + np.min(np.abs(interp_lut[idx, idy, :] - coherence_kz_min_mat[i_az, i_rg])) ** 2
                    )
                    if val < min_val:
                        min_pos = idx
                        min_val = val

            min_positions[i_az, i_rg] = min_pos


def polarimetric_optimization(
    coherence_for_baseline_combinations: np.ndarray,
) -> np.ndarray:
    """
    Polarimetric optimization

    Parameters
    ----------
    coherence_for_baseline_combinations: np.ndarray
    dimensions [P x P x N x num_az x num_rg] or [P x P x N]
        Where
        P, number of polarizations
        N number of baselines combinations:
            the ordering of combinations is
            N = 0 -> Baselines 0-1
            N = 1 -> Baselines 0-2 (present only if num_imms = 3)
            N = 2 -> Baselines 1-2 (present only if num_imms = 3)

    Returns
    -------
    optimized_coherence: np.ndarray
        dimensions [P x num_az x num_rg] or [P,]
    """
    # if polarization_index is not None:
    #     return coherence_for_baseline_combinations[
    #         polarization_index, polarization_index
    #     ].copy()

    return np.trace(coherence_for_baseline_combinations, axis1=0, axis2=1) / 3  # = optimized_coherence


def range_decorrelation_factor_computation(
    vertical_wavenumber_mat: np.ndarray,
    resolution_rg: float,
    cos_local_incidence: np.ndarray,
) -> np.ndarray:
    """
    Range decorrelation compensation factor computation (not for error model computation) (3.8)
    See also: range_decorrelation_compensation

    Parameters
    ----------
    vertical_wavenumber_mat: np.ndarray
        vertical wavenumber, for all the baseline combinations
        dimensions [N x num_az x num_rg] or [N,]
    resolution_rg: float
        Slant range resolution [m]
    cos_local_incidence: np.ndarray
        cosine of the local incidence angle, dimensions [num_az x num_rg]
        (broadcast on the baseline combinations).

    Returns
    -------
    rg_deco: np.ndarray
        range decorrelation coherence compensation factor
    """
    vertical_wavenumber_mat = vertical_wavenumber_mat * cos_local_incidence
    rg_deco = 1 - np.abs(resolution_rg / (2 * np.pi / vertical_wavenumber_mat))

    return rg_deco


def range_decorrelation_compensation(
    optimized_coherence_mat: np.ndarray,
    rg_deco: np.ndarray,
) -> np.ndarray:
    """
    Range decorrelation compensation (not for error model computation) (3.8)

    Parameters
    ----------
    optimized_coherence_mat: np.ndarray
        dimensions [P x num_az x num_rg] or [P,]
    rg_deco: np.ndarray
        range decorrelation coherence compensation factor

    Returns
    -------
    optimized_coherence_deco: np.ndarray
        range decorrelation compensated coherence
    """

    return optimized_coherence_mat / rg_deco


def _discard_out_of_range_wavenumbers(
    vertical_wavenumber_list: list[np.ndarray],
    vertical_wavenumber_valid_values_limits: MinMaxType,
) -> None:
    """
    Discard the vertical wavenumbers out of the AUX PP2 2A limits

    Set to NaN (in place, element by element of the list) the vertical wavenumbers whose absolute value is out of the
    AUX PP2 2A limits. The reference acquisition (all zero wavenumbers) is skipped.

    Parameters
    ----------
    vertical_wavenumber_list: list[np.ndarray]
        M vertical wavenumbers, one for each acquisition, each of dimensions [N_az x N_rg]; the items of the list are
        replaced in place
    vertical_wavenumber_valid_values_limits: MinMaxType
        min and max values of valid vertical wavenumbers (in absolute value) [rad/m], values outside will be masked out
    """
    bps_logger.info(
        f"    discarding vertical wavenumber values out of AUX PP2 2A limits [{vertical_wavenumber_valid_values_limits.min}, {vertical_wavenumber_valid_values_limits.max}] [rad/m]:"
    )  # this is done inside the for cycles above
    for idx_acq in range(len(vertical_wavenumber_list)):
        # Moved here this check, first it was in height estimation cycle

        num_removed_pixels = 0
        if not np.nanmean(np.abs(vertical_wavenumber_list[idx_acq])) < 0.00001:  # searching the reference
            # The reference acquisition having all zero wavenumbers should not be passed through here to avoid discarding all values
            num_removed_pixels = np.sum(
                np.logical_or(
                    np.abs(vertical_wavenumber_list[idx_acq]) < vertical_wavenumber_valid_values_limits.min,
                    np.abs(vertical_wavenumber_list[idx_acq]) > vertical_wavenumber_valid_values_limits.max,
                )
            )

            # Update vertical_wavenumber_list[idx_acq], setting to NaN all values < of the min (in abs)
            vertical_wavenumber_list[idx_acq] = np.where(
                np.abs(vertical_wavenumber_list[idx_acq]) < vertical_wavenumber_valid_values_limits.min,
                np.nan,
                vertical_wavenumber_list[idx_acq],
            )

            # Update vertical_wavenumber_list[idx_acq], setting to NaN all values > of the max (in abs)
            vertical_wavenumber_list[idx_acq] = np.where(
                np.abs(vertical_wavenumber_list[idx_acq]) > vertical_wavenumber_valid_values_limits.max,
                np.nan,
                vertical_wavenumber_list[idx_acq],
            )

        bps_logger.warning(
            f"        {num_removed_pixels / vertical_wavenumber_list[idx_acq].size * 100:2.3f}% of vertical wavenumbers pixels removed for acquisition {idx_acq + 1} of {len(vertical_wavenumber_list)}"
        )
