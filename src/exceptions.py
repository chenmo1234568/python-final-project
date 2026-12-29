# -*- coding: utf-8 -*-
"""Custom exceptions used across the project.

The hierarchy separates data-loading failures, schema violations, data-quality
problems and modelling-configuration errors, so callers can handle each case
without parsing error strings.
"""
from __future__ import annotations


class ProjectError(Exception):
    """Base class for all expected, user-facing project errors."""


class DataLoadError(ProjectError):
    """Raised when the CSV file cannot be located, opened or parsed."""


class SchemaError(ProjectError):
    """Raised when required columns or expected data types are missing."""


class DataQualityError(ProjectError):
    """Raised when values violate documented ranges, labels or sample rules."""


class ModelConfigurationError(ProjectError):
    """Raised for an unknown model or an invalid modelling specification."""


class ModelingError(ProjectError):
    """Raised when a model cannot be fitted or evaluated."""
