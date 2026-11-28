from schemas import ConditionUpdate, SearchConditions


LIST_FIELDS = {
    "industry",
    "headquarters_location",
    "ai_related.technologies",
    "ai_related.use_cases",
}


def apply_updates(
    conditions: SearchConditions, updates: list[ConditionUpdate]
) -> SearchConditions:
    data = conditions.model_dump()
    for update in updates:
        if update.field == "all_employee_count":
            if update.operation != "delete" or update.value is not None:
                raise ValueError("all_employee_count only supports delete without a value")
            data["employee_count"] = None
            continue

        parts = update.field.split(".")
        target = data
        if len(parts) == 2:
            if target[parts[0]] is None:
                target[parts[0]] = {}
            target = target[parts[0]]
        key = parts[-1]

        if update.operation == "delete":
            if update.value is not None:
                raise ValueError("delete must not have a value")
            target[key] = None
        elif update.operation in ("add", "remove"):
            if update.field not in LIST_FIELDS or not isinstance(update.value, list):
                raise ValueError("add/remove require a list field and list value")
            current = target.get(key) or []
            if update.operation == "add":
                target[key] = list(dict.fromkeys(current + update.value))
            else:
                target[key] = [item for item in current if item not in update.value]
        elif update.value is None:
            raise ValueError("set requires a value")
        else:
            target[key] = update.value

    if data["employee_count"] is not None and not any(
        value is not None for value in data["employee_count"].values()
    ):
        data["employee_count"] = None
    return SearchConditions.model_validate(data)
