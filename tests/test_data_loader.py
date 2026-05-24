import json
import pytest

from data_loader import extract_all_numbers, get_json_skeleton, load_json

FIXTURES = "tests/fixtures"


# ---------------------------------------------------------------------------
# load_json
# ---------------------------------------------------------------------------

class TestLoadJson:
    def test_loads_sales_fixture(self):
        data = load_json(f"{FIXTURES}/sales.json")
        assert isinstance(data, dict)
        assert "summary" in data

    def test_loads_server_logs_fixture(self):
        data = load_json(f"{FIXTURES}/server_logs.json")
        assert "incidents" in data

    def test_loads_hr_metrics_fixture(self):
        data = load_json(f"{FIXTURES}/hr_metrics.json")
        assert "departments" in data

    def test_invalid_json_raises_value_error(self, tmp_path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Невалидный JSON"):
            load_json(str(bad_file))

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_json("nonexistent/path/data.json")


# ---------------------------------------------------------------------------
# extract_all_numbers
# ---------------------------------------------------------------------------

class TestExtractAllNumbers:
    def test_flat_dict(self):
        data = {"a": 1, "b": 2.5, "c": "text", "d": True}
        result = extract_all_numbers(data)
        # bool не должен попадать в числа
        assert result == {1.0, 2.5}

    def test_nested_dict(self):
        data = {"outer": {"inner": 42, "deep": {"value": 3.14}}}
        result = extract_all_numbers(data)
        assert result == {42.0, 3.14}

    def test_list_of_numbers(self):
        result = extract_all_numbers([10, 20, 30.5])
        assert result == {10.0, 20.0, 30.5}

    def test_list_of_dicts(self):
        data = [{"x": 1}, {"x": 2}, {"x": 1}]  # дубликаты → set схлопывает
        result = extract_all_numbers(data)
        assert result == {1.0, 2.0}

    def test_all_values_are_float(self):
        data = {"a": 7, "b": 3.3}
        result = extract_all_numbers(data)
        assert all(isinstance(v, float) for v in result)

    def test_empty_dict(self):
        assert extract_all_numbers({}) == set()

    def test_empty_list(self):
        assert extract_all_numbers([]) == set()

    def test_sales_fixture_contains_known_numbers(self):
        data = load_json(f"{FIXTURES}/sales.json")
        result = extract_all_numbers(data)
        # Конкретные числа из fixtures/sales.json
        assert 312480550.0 in result   # summary.total_revenue
        assert 18742.0 in result        # summary.total_orders
        assert 0.028 in result          # summary.return_rate
        assert 4.7 in result            # products[0].avg_rating (SKU-001)

    def test_server_logs_fixture_contains_anomaly_values(self):
        data = load_json(f"{FIXTURES}/server_logs.json")
        result = extract_all_numbers(data)
        assert 87.0 in result    # INC-2026-041: duration_min
        assert 85.7 in result    # host db-primary: avg_cpu_pct
        assert 80.0 in result    # anomaly_flags[db-primary].threshold

    def test_bool_excluded(self):
        data = {"flag": True, "count": 5}
        result = extract_all_numbers(data)
        assert 1.0 not in result  # True не должен стать 1.0
        assert 5.0 in result


# ---------------------------------------------------------------------------
# get_json_skeleton
# ---------------------------------------------------------------------------

class TestGetJsonSkeleton:
    def test_flat_types(self):
        data = {"name": "Alice", "age": 30, "active": True, "score": 9.5}
        skeleton = get_json_skeleton(data)
        assert skeleton["name"] == "str"
        assert skeleton["age"] == "int"
        assert skeleton["active"] == "bool"
        assert skeleton["score"] == "float"

    def test_nested_dict_recurses(self):
        data = {"summary": {"total": 100, "label": "test"}}
        skeleton = get_json_skeleton(data)
        assert isinstance(skeleton["summary"], dict)
        assert skeleton["summary"]["total"] == "int"

    def test_list_of_dicts(self):
        data = {"items": [{"id": 1, "val": "a"}, {"id": 2, "val": "b"}]}
        skeleton = get_json_skeleton(data)
        assert "list[dict]" in skeleton["items"]
        assert "id" in skeleton["items"]
        assert "2 items" in skeleton["items"]

    def test_list_of_primitives(self):
        data = {"tags": ["alpha", "beta", "gamma"]}
        skeleton = get_json_skeleton(data)
        assert "list[str]" in skeleton["tags"]
        assert "3 items" in skeleton["tags"]

    def test_empty_list(self):
        data = {"empty": []}
        skeleton = get_json_skeleton(data)
        assert skeleton["empty"] == "list[empty]"

    def test_no_values_in_skeleton(self):
        data = {"revenue": 999999.99, "name": "secret"}
        skeleton = get_json_skeleton(data)
        assert 999999.99 not in skeleton.values()
        assert "secret" not in skeleton.values()

    def test_sales_fixture_skeleton_keys(self):
        data = load_json(f"{FIXTURES}/sales.json")
        skeleton = get_json_skeleton(data)
        assert set(skeleton.keys()) == {
            "meta", "summary", "monthly_revenue", "products",
            "categories", "regions", "channels",
            "sales_funnel", "sales_reps", "anomaly_flags",
        }
        # summary — вложенный dict, должен быть рекурсивно развёрнут
        assert isinstance(skeleton["summary"], dict)

    def test_hr_fixture_departments_skeleton(self):
        data = load_json(f"{FIXTURES}/hr_metrics.json")
        skeleton = get_json_skeleton(data)
        assert "list[dict]" in skeleton["departments"]
