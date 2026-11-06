import pandas as pd
import pytest

from src.domain import rules as dm
from src.domain.errors import Unanswerable
from src.domain.synonyms import canon_name

T = pd.Timestamp


def _biz(orders, asof="2026-01-31", **tables):
    return dm.Biz({"orders": pd.DataFrame(orders), **{k: pd.DataFrame(v) for k, v in tables.items()}}, asof)


def _debt_orders():
    return dict(order_id=["A", "B", "C"], order_date=[T("2026-01-10")] * 3, status=["hoàn thành"] * 3,
                customer_id=["K1", "K2", "K3"], payment_method=["ghi nợ", "ghi nợ", "tiền mặt"],
                total_payable=[100.0, 200.0, 50.0])


def test_debt_payments_split_at_order_date():
    pay = dict(order_id=["A", "A", "B"], pay_time=[T("2026-01-10 09:00"), T("2026-01-20"), T("2026-01-25")],
               amount=[30.0, 20.0, 200.0], method=["tiền mặt"] * 3)
    B = _biz(_debt_orders(), payments=pay)
    # C (cash, no payment row) counts as paid at purchase
    assert dm.total_debt(B, "2026-01-15") == 70 + 200
    assert dm.total_debt(B, "2026-01-31") == 50
    assert dm.new_debt(B, dm.month(2026, 1)) == 70 + 200
    assert dm.repayments(B, dm.month(2026, 1)) == 220
    assert dm.debt_age_buckets(B, "2026-01-15") == [270, 0, 0]


def test_paid_at_purchase_only_without_early_payment_rows():
    o = _debt_orders()
    o["paid_at_purchase"] = [30.0, 50.0, 50.0]
    pay = dict(order_id=["A", "B"], pay_time=[T("2026-01-10"), T("2026-01-20")], amount=[30.0, 100.0])
    B = _biz(o, payments=pay)
    # A: row on order date (paid_at ignored, no double count); B: no early row -> paid_at 50 + later 100
    assert dm.debt_by_order(B, "2026-01-31").to_dict() == {"A": 70.0, "B": 50.0}
    assert dm.new_debt(B, dm.month(2026, 1)) == 70 + 150


def test_cumulative_paid_column_ignored():
    o = dict(order_id=list("ABCD"), order_date=[T("2026-01-10")] * 4, status=["hoàn thành"] * 4,
             customer_id=list("KLMN"), payment_method=["ghi nợ"] * 4, total_payable=[100.0] * 4,
             paid_at_purchase=[100.0] * 4)
    pay = dict(order_id=list("ABCD"), pay_time=[T("2026-01-20")] * 4, amount=[100.0] * 4)
    B = _biz(o, payments=pay)
    assert dm.total_debt(B, "2026-01-15") == 400
    assert dm.total_debt(B, "2026-01-31") == 0


def test_no_paid_source_unanswerable():
    B = _biz(_debt_orders())
    with pytest.raises(Unanswerable):
        dm.total_debt(B)


def _sales_biz(**kw):
    o = dict(order_id=["1", "2", "3", "4"], order_date=[T("2026-01-05"), T("2026-01-05"), T("2026-01-06"), T("2026-01-06")],
             status=["hoàn thành", "hoàn thành", "huỷ", "hoàn thành"], customer_id=["K1", "K2", "K1", None],
             channel=["store", "zalo", "store", "store"],
             order_time=[T("2026-01-05 07:00"), T("2026-01-05 15:00"), T("2026-01-06 08:00"), T("2026-01-06 08:30")])
    o.update(kw)
    li = dict(order_id=["1", "2", "3", "4"], product_code=["P1", "P2", "P1", "P2"], product_name=["Lạc rang", "Bia lon", "Lạc rang", "Bia lon"],
              qty=[1.0, 2.0, 1.0, 3.0], amount=[100.0, 50.0, 100.0, 75.0])
    cu = dict(customer_id=["K1", "K2"], customer_name=["An", "Bình"], group=["sỉ", "lẻ"])
    pr = dict(product_code=["P1", "P2"], product_name=["Đậu phộng rang", "Bia lon"], base_unit=["gói", "lon"])
    return _biz(o, lines=li, customers=cu, products=pr)


def test_filter_parity_and_group_fallback():
    B = _sales_biz(customer_group=[None] * 4)
    p = dm.month(2026, 1)
    assert dm.revenue(B, p, customer_group="sỉ") == 100
    assert dm.order_count(B, p, channel="store") == 2
    assert dm.avg_order_value(B, p, channel="store") == 88  # (100+75)/2 = 87.5 -> 88
    assert dm.order_count(B, p, customer_group="lẻ") == 1


def test_shift_and_peak_hour():
    B = _sales_biz()
    p = dm.month(2026, 1)
    assert dm.revenue(B, p, shift="chiều") == 50
    assert dm.peak_hour(B, p) == 7  # ties 7h vs 8h... 7:00(1), 8:30(1), 15:00(1) -> earliest
    B2 = _sales_biz(order_time=[T("2026-01-05")] * 2 + [T("2026-01-06")] * 2)
    with pytest.raises(Unanswerable):
        dm.revenue(B2, p, shift="sáng")
    with pytest.raises(Unanswerable):
        dm.peak_hour(B2, p)


def test_synonyms_and_find_product():
    assert canon_name("Lạc rang") == canon_name("Đậu phộng rang")
    assert canon_name("Thịt lợn") == canon_name("thịt heo")
    assert canon_name("Bia lon") != canon_name("Bia heo")
    assert canon_name("Cốc sạc 20W") == canon_name("Củ sạc 20W")
    B = _sales_biz()
    assert B.find_product("lac rang") == "P1"
    assert B.find_product("Bia lon 330") == "P2"


def test_unit_qty_days_and_customers():
    B = _sales_biz()
    p = dm.month(2026, 1)
    assert dm.unit_qty(B, p, "lon") == 5
    assert dm.busiest_day(B, p) == "2026-01-05"
    assert dm.loyal_customer(B, p) == "An"
    assert dm.best_month(B, [dm.month(2026, 1)]) == "2026-01"
    assert dm.weekday_avg(B, p, 0, by="orders") == round(2 / 4, 2)  # 2026-01-05 is a Monday; 4 Mondays


def test_lots_expiry():
    lots = dict(lot_id=["L1", "L2", "L3"], product_code=["P1", "P1", "P2"], receipt_date=[T("2025-12-01")] * 3,
                expiry=[T("2026-02-10"), T("2026-06-01"), T("2026-02-20")], qty_base_in=[10.0, 10.0, 5.0],
                unit_cost_base=[2.0, 3.0, 4.0])
    ls = dict(order_id=["1", "2"], line_no=[1, 1], lot_id=["L1", "L3"], qty_base=[4.0, 5.0], qty_base_returned=[1.0, 0.0])
    B = _sales_biz()
    B.t["lots"], B.t["lot_sales"] = pd.DataFrame(lots), pd.DataFrame(ls)
    assert dm.expiring_value(B, 30) == 7 * 2
    assert dm.expiring_products(B, 200, names=False) == ["P1"]
    assert dm.nearest_expiry(B, "P1") == "2026-02-10"


def test_repair_jobs_and_installments():
    assert "thay_nhot" in dm.job_labels("nhớt Motul") and "nhot_lap" not in dm.job_labels("nhớt Motul")
    assert dm.job_labels("dầu láp") == {"nhot_lap"}
    assert "va" in dm.job_labels("vá ruột") and "thay_ruot" not in dm.job_labels("vá ruột")
    assert "sua_dien" not in dm.job_labels("thay bóng đèn")
    assert dm.phone_model("iPhone 13 128GB Xanh") == "iPhone 13" and dm.phone_model("Nokia 105 4G") == "Nokia 105 4G"
    assert dm.phone_brand("iPhone 13 128GB") == "Apple"
    o = dict(order_id=["G1"], order_date=[T("2026-01-01")], status=["hoàn thành"], customer_id=["K1"],
             payment_method=["trả góp"], total_payable=[300.0])
    ins = dict(order_id=["G1"] * 3, due_date=[T("2026-02-01"), T("2026-03-01"), T("2026-04-01")],
               amount_due=[100.0] * 3, paid_amount=[100.0, None, None], paid_date=[T("2026-02-01"), None, None])
    B = _biz(o, asof="2026-03-02", installments=ins)
    assert dm.installment_remaining(B, B.asof) == 200
    assert dm.installment_overdue(B, B.asof) == 100
    assert dm.overdue_customers(B, "2026-03-01") == 0  # due exactly today is not overdue
    assert dm.installments_due_count(B, "K1", B.asof) == 2
