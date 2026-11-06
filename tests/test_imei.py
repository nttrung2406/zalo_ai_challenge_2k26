import pandas as pd

from src.domain.parsing import parse_imeis


def test_parse_imeis_dual_sim_and_numeric_cells():
    assert parse_imeis("352349850689238 / 355905236706801") == ("352349850689238", "355905236706801")
    assert parse_imeis(353862268796170.0) == ("353862268796170",)
    assert parse_imeis("353862268796170.0") == ("353862268796170",)
    assert parse_imeis(" 353862268796170 ") == ("353862268796170",)
    assert parse_imeis(None) == () and parse_imeis(float("nan")) == () and parse_imeis(pd.NA) == ()


def test_finalize_normalises_imei_cells_and_adds_devices_idempotently():
    from src.domain.metrics.industry import warrantied_units  # noqa: F401  (import check)
    from src.domain.schema import finalize_tables
    t = {"orders": pd.DataFrame({"order_id": ["1"]}),
         "lines": pd.DataFrame({"order_id": ["1", "1"], "product_name": ["IP13", "Ốp"],
                                "imei": ["357397448735935 / 359538277412892", None], "qty": [2.0, 1.0],
                                "amount": [2.0, 1.0]}),
         "warranty": pd.DataFrame({"imei": [359538277412892.0]})}
    for _ in range(2):  # generated loaders may call finalize_tables themselves before the pipeline's wrapper does
        t = finalize_tables(t)
        assert t["warranty"].imei.tolist() == ["359538277412892"]
        assert t["lines"].imei.iloc[0] == "357397448735935 / 359538277412892"
        assert t["devices"].imei.tolist() == ["357397448735935", "359538277412892"]
        assert set(t["devices"].imei) & set(t["warranty"].imei) == {"359538277412892"}
