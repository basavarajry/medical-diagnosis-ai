"""Application-wide model and service singletons."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from utils.audit_logger import AuditLogger
from utils.cloudwatch_logger import CloudWatchLogger

if TYPE_CHECKING:
    from utils.inference import ChestXrayInference
    from utils.report_inference import ReportInference
    from utils.segmentation_inference import SegmentationInference


@dataclass
class AppState:
    xray_predictor: Optional[Any] = None
    mri_predictor: Optional[Any] = None
    covid_predictor: Optional[Any] = None
    segmenter: Optional[Any] = None
    report_generator: Optional[Any] = None
    audit: AuditLogger = field(default_factory=AuditLogger)
    cloudwatch: CloudWatchLogger = field(default_factory=CloudWatchLogger)


app_state = AppState()
