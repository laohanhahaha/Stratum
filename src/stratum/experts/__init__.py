"""Explicit user-selected Expert Profile packages, validation, and session lifecycle."""

from .controller import EXPERT_EXTENSION_NAMESPACE, ExpertSessionController
from .manager import (
    ExpertLoadDiagnostic,
    ExpertManager,
    ExplicitExpertMention,
    parse_explicit_expert_command,
)
from .models import (
    EXPERT_SCHEMA_VERSION,
    ExpertActivationResult,
    ExpertManifest,
    ExpertScope,
    ExpertValidationError,
    validate_expert_directory,
)
from .yaml_parser import dump_profile_yaml, parse_profile_yaml

__all__ = [
    "EXPERT_EXTENSION_NAMESPACE",
    "EXPERT_SCHEMA_VERSION",
    "ExpertActivationResult",
    "ExpertLoadDiagnostic",
    "ExpertManager",
    "ExpertManifest",
    "ExpertScope",
    "ExpertSessionController",
    "ExpertValidationError",
    "ExplicitExpertMention",
    "dump_profile_yaml",
    "parse_explicit_expert_command",
    "parse_profile_yaml",
    "validate_expert_directory",
]
