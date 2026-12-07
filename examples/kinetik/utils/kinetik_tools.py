# Copyright [2021-2026] Thanh Nguyen
# Copyright [2022-2024] [CNRS, Toward SAS]

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""KINETIK arm (endurance docking arm) tools: geometric calibration only."""

from __future__ import annotations

from typing import Any, List

import numpy as np

from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import calc_updated_fkm
from figaroh.utils.error_handling import handle_calibration_errors


class KinetikCalibration(BaseCalibration):
    """Geometric calibration of the 6-joint KINETIK arm.

    Same cost function as the UR10 reference: SE3 log-map residuals with
    unit-aware weighting (metres vs radians).
    """

    @handle_calibration_errors
    def __init__(
        self,
        robot: Any,
        config_file: str = "config/kinetik_unified_config.yaml",
        del_list: List[int] | None = None,
    ) -> None:
        """Initialise KINETIK calibration.

        Args:
            robot: KINETIK robot model loaded with FIGAROH
            config_file: Path to the unified configuration YAML file
            del_list: Sample indices to exclude from calibration
        """
        super().__init__(robot, config_file, del_list or [])

    def cost_function(self, var: np.ndarray) -> np.ndarray:
        """Weighted SE3 log-map residuals for parameter vector ``var``."""
        PEEe = calc_updated_fkm(
            self.model, self.data, var, self.q_measured, self.calib_config
        )
        raw_residuals = self._compute_logmap_residuals(self.PEE_measured, PEEe)
        return self.apply_measurement_weighting(
            raw_residuals, pos_weight=1.0, orient_weight=0.5
        )
