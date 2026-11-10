import pandas as pd

from src.adapters.sandbox.loader_runner import InProcessLoaderRunner
from src.adapters.storage.loader_library import FileLoaderLibrary
from src.application.loader_generation import TrackingRaw, unrepresented_columns, unused_files, with_finalizer
from src.application.column_align import raw_profiles
from src.application.loader_library import LoaderMatcher, raw_signature, readme_last_date, similarity

GOOD = '''
def load(raw):
    k = next(k for k in raw if k.startswith("ban_hang"))
    df = table(raw, k, 0)
    o = pd.DataFrame({"order_id": df["Ma don"].astype(str), "order_date": df["Ngay"].map(parse_date),
                      "status": "hoàn thành"}).drop_duplicates("order_id")
    li = pd.DataFrame({"order_id": df["Ma don"].astype(str), "product_name": df["Hang"],
                       "qty": df["SL"].map(parse_number), "amount": df["Tien"].map(parse_money)})
    return {"orders": o, "lines": li}
'''
BROKEN = GOOD.replace('df["Tien"]', 'df["Thanh tien"]')  # a sibling template's column name


def _raw(n=40, last="2026-03-31"):
    days = pd.date_range(end=last, periods=n)
    rows = [["Ma don", "Ngay", "Hang", "SL", "Tien"]] + [
        [f"HD{i}", d.strftime("%d/%m/%Y"), "Coca", "2", "20.000đ"] for i, d in enumerate(days)]
    return {"ban_hang_2026.csv": pd.DataFrame(rows)}


def _lib(tmp_path, **codes):
    lib = FileLoaderLibrary(str(tmp_path / "lib"))
    for name, code in codes.items():
        lib.add(name, code, raw_signature(_raw()))
    return lib


def test_signature_ignores_years_and_months_and_ranks_same_layout_first():
    a, b = raw_signature(_raw()), raw_signature({"ban_hang_2025.csv": _raw()["ban_hang_2026.csv"]})
    other = raw_signature({"kho.csv": pd.DataFrame([["Ma hang", "Ton"], ["A", 1]])})
    assert similarity(a, b) == 1.0 and similarity(a, other) < 0.2


def test_readme_last_date():
    assert readme_last_date("- Dữ liệu có đến hết 24/08/2026.") == pd.Timestamp("2026-08-24")
    assert readme_last_date("no date") is None


def test_matcher_accepts_a_working_loader_and_returns_a_near_miss_otherwise(tmp_path):
    readme = "Dữ liệu có đến hết 31/03/2026."
    m = LoaderMatcher(_lib(tmp_path, biz_a=GOOD), InProcessLoaderRunner(), log=lambda s: None, prepare=with_finalizer)
    acc, near, rep = m.match("new", _raw(), readme, unused_files, unrepresented_columns, tracking=TrackingRaw)
    assert acc == GOOD and "ACCEPT" in rep[0]

    m = LoaderMatcher(_lib(tmp_path / "x", biz_b=BROKEN), InProcessLoaderRunner(), log=lambda s: None)
    acc, near, rep = m.match("new", _raw(), readme, unused_files, unrepresented_columns, tracking=TrackingRaw)
    assert acc is None and near == BROKEN and "error" in rep[0]  # a close template is still the repair seed


def test_matcher_rejects_data_that_stops_before_the_readme_date_and_skips_own_loader(tmp_path):
    m = LoaderMatcher(_lib(tmp_path, biz_a=GOOD), InProcessLoaderRunner(), log=lambda s: None)
    acc, near, rep = m.match("new", _raw(last="2025-12-31"), "Dữ liệu có đến hết 31/03/2026.", unused_files,
                             unrepresented_columns, tracking=TrackingRaw)
    assert acc is None and near == GOOD and "README" in rep[0]
    acc, _, rep = m.match("biz_a", _raw(), "", unused_files, unrepresented_columns, tracking=TrackingRaw)
    assert acc is None and rep == []


def _renamed_raw():
    """Same template, synonym headers in another order, one extra column, a title row above the header."""
    base = _raw()["ban_hang_2026.csv"]
    df = base.iloc[1:].copy()
    df = df[[4, 2, 0, 3, 1]]  # Tien, Hang, Ma don, SL, Ngay
    df.insert(2, "x", "ghi chú")
    header = ["Thành tiền", "Tên hàng", "Ghi chu", "Số CT", "S.L", "Ngày bán"]
    rows = [["BÁO CÁO BÁN HÀNG"] + [None] * 5, header] + df.values.tolist()
    return {"bao_cao_ban.csv": pd.DataFrame(rows)}


def test_column_map_lets_a_sibling_template_loader_read_renamed_shuffled_columns(tmp_path):
    lib = FileLoaderLibrary(str(tmp_path / "lib"))
    lib.add("biz_a", GOOD, {**raw_signature(_raw()), "tables": raw_profiles(_raw())})
    m = LoaderMatcher(lib, InProcessLoaderRunner(), log=lambda s: None, prepare=with_finalizer)
    acc, near, rep = m.match("new", _renamed_raw(), "Dữ liệu có đến hết 31/03/2026.", unused_files,
                             unrepresented_columns, tracking=TrackingRaw)
    assert acc is not None and "_DM_COLUMN_MAP" in acc, rep
    assert any("column map: ACCEPT" in r for r in rep)


def test_status_values_map_by_meaning_to_the_template_vocabulary():
    from src.application.column_align import value_map
    lib = ["Hoàn thành", "Đã hủy", "Trả hàng", "Đang giao"]
    new = ["Xong", "Huỷ bỏ", "Khách trả lại", "Đang vận chuyển", "hoàn thành", "Khác"]
    assert value_map(new, lib) == {"Xong": "Hoàn thành", "Huỷ bỏ": "Đã hủy", "Khách trả lại": "Trả hàng",
                                   "Đang vận chuyển": "Đang giao", "hoàn thành": "Hoàn thành"}


def test_summary_row_mask_finds_subtotals_and_repeated_headers():
    from src.domain.raw_tables import summary_row_mask
    df = pd.DataFrame([["Mã", "Ngày", "Hàng", "Tiền"], ["HD1", "01/05/2026", "Coca", "10"],
                       ["Tổng 01/05", None, None, "10"], ["Mã", "Ngày", "Hàng", "Tiền"], ["HD2", "02/05/2026", "Tổng hợp gia vị", "5"]])
    assert summary_row_mask(df, 0).tolist() == [False, False, True, True, False]  # a product named 'Tổng hợp...' stays
