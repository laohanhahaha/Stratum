"""Centralized shared resource management, SemVer dependency resolution, and transactional installs."""

from .manager import DEFAULT_BUILTIN_PLUGINS, LOCK_SCHEMA_VERSION, ResourceManager
from .models import (
    ApplyResult,
    DependencyCheckItem,
    DependencyLevel,
    DependencyReport,
    DependencySpec,
    InstallPlan,
    InstallPlanItem,
    PlanAction,
    ResourceKind,
    ResourcePolicy,
    ResourceRecord,
    ResourceStatus,
)
from .security import (
    assert_no_secrets,
    compute_directory_sha256,
    confine_path,
    contains_secret_value,
    is_secret_key,
    validate_package_directory,
)
from .semver import SemVer, parse_semver, satisfies, satisfies_all, validate_constraint
from .sources import LocalDirectorySource, ResourceCandidate, ResourceSource

__all__ = [
    "DEFAULT_BUILTIN_PLUGINS",
    "LOCK_SCHEMA_VERSION",
    "ApplyResult",
    "DependencyCheckItem",
    "DependencyLevel",
    "DependencyReport",
    "DependencySpec",
    "InstallPlan",
    "InstallPlanItem",
    "LocalDirectorySource",
    "PlanAction",
    "ResourceCandidate",
    "ResourceKind",
    "ResourceManager",
    "ResourcePolicy",
    "ResourceRecord",
    "ResourceSource",
    "ResourceStatus",
    "SemVer",
    "assert_no_secrets",
    "compute_directory_sha256",
    "confine_path",
    "contains_secret_value",
    "is_secret_key",
    "parse_semver",
    "satisfies",
    "satisfies_all",
    "validate_constraint",
    "validate_package_directory",
]
