import pytest
from pydantic import ValidationError

from schemas import ConditionUpdate, SearchConditions
from state import apply_updates


def test_updates_preserve_other_conditions_and_support_explicit_deletion():
    conditions = SearchConditions(
        industry=["manufacturing"],
        headquarters_location=["Tokyo", "Kanagawa"],
        employee_count={"min": 500},
    )
    updated = apply_updates(
        conditions,
        [
            ConditionUpdate(field="headquarters_location", operation="set", value=["Kanagawa"]),
            ConditionUpdate(field="all_employee_count", operation="delete"),
        ],
    )
    assert updated.industry == ["manufacturing"]
    assert updated.headquarters_location == ["Kanagawa"]
    assert updated.employee_count is None
    assert conditions.employee_count.min == 500


def test_list_add_and_remove_preserve_other_values():
    conditions = SearchConditions(industry=["manufacturing"])
    updated = apply_updates(
        conditions,
        [
            ConditionUpdate(field="industry", operation="add", value=["retail"]),
            ConditionUpdate(field="industry", operation="remove", value=["manufacturing"]),
        ],
    )
    assert updated.industry == ["retail"]


def test_deleting_both_employee_bounds_removes_empty_range():
    conditions = SearchConditions(employee_count={"min": 500})
    updated = apply_updates(conditions, [
        ConditionUpdate(field="employee_count.min", operation="delete"),
        ConditionUpdate(field="employee_count.max", operation="delete"),
    ])
    assert updated.employee_count is None


def test_invalid_updates_are_rejected_without_mutating_original():
    conditions = SearchConditions(industry=["manufacturing"])
    with pytest.raises((ValueError, ValidationError)):
        apply_updates(
            conditions,
            [
                ConditionUpdate(field="industry", operation="set", value=["retail"]),
                ConditionUpdate(field="employee_count.min", operation="set", value=True),
            ],
        )
    assert conditions.industry == ["manufacturing"]
