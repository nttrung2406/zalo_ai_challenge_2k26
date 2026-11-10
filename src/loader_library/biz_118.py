import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
Biz 118 Data Notes:
- Business type: Construction materials store (Vật liệu xây dựng).
- Data date range: 2025-02-01 to 2026-09-10.
- Tables included:
  1. orders: Sales orders extracted from monthly sales details (`So_chi_tiet_ban_hang.xlsx`), enriched with delivery details, debt/terms, and order-level attributes.
  2. lines: Order item lines. `Số lượng quy đổi` from raw data is used directly as `qty_base`.
  3. products: Product catalog from `Danh sách hàng hóa.xlsx`.
  4. units: Unit conversions parsed from README conversion rules.
  5. deliveries: Delivery slips from `Bảng kê phiếu giao hàng.xlsx`.
  6. debt_terms: Debt payment terms from `Chi tiết công nợ theo hạn.xlsx`.
- Limitations & Judgement Calls:
  - No cost price is provided in the raw files (`cost_unit`, `cost_base` are NaN).
  - Customer codes are absent; customer names are preserved as written.
  - Payment method is omitted (`payment_method` column removed from `orders` since the raw data has no payment column, addressing the execution report warning).
  - Returns / cancellations are mapped strictly from status labels ('hủy', 'hàng trả về', 'Trả hàng', 'Không giao được' -> 'huỷ' or 'trả hàng').
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # 1. Products Catalog
    prod_raw = raw.get("Danh sách hàng hóa.xlsx::Sheet1")
    products = []
    if prod_raw is not None:
        p_df = table(prod_raw, "Danh sách hàng hóa.xlsx::Sheet1", 0)
        for _, row in p_df.iterrows():
            code = str(row.get("Mã hàng hóa", "")).strip()
            name = str(row.get("Tên hàng hóa", "")).strip()
            group = str(row.get("Nhóm hàng hóa", "")).strip()
            unit = str(row.get("Đơn vị tính", "")).strip()
            if code and code != "nan":
                products.append({
                    "product_code": code,
                    "product_name": name,
                    "group": group if group != "nan" else None,
                    "base_unit": unit if unit != "nan" else None,
                    "cost_base": np.nan,
                    "price": np.nan,
                    "aliases": [],
                    "is_rx": False,
                    "active_ingredient": None,
                    "brand": None,
                    "size_label": None,
                    "is_goods": True,
                    "active": True
                })
    products_df = pd.DataFrame(products) if products else pd.DataFrame(columns=[
        "product_code", "product_name", "group", "base_unit", "cost_base", "price",
        "aliases", "is_rx", "active_ingredient", "brand", "size_label", "is_goods", "active"
    ])

    # 2. Units Conversion Rules (from README)
    conversion_data = [
        {"product_name": "Xi măng Hà Tiên PCB40 bao 50kg", "unit": "tấn", "factor": 20.0},
        {"product_name": "Xi măng INSEE Power-S bao 50kg", "unit": "tấn", "factor": 20.0},
        {"product_name": "Cát xây tô", "unit": "xe 4m3", "factor": 4.0},
        {"product_name": "Cát bê tông", "unit": "xe 4m3", "factor": 4.0},
        {"product_name": "Cát san lấp", "unit": "xe 4m3", "factor": 4.0},
        {"product_name": "Đá 1x2", "unit": "xe 4m3", "factor": 4.0},
        {"product_name": "Đá 4x6", "unit": "xe 4m3", "factor": 4.0},
        {"product_name": "Đá mi bụi", "unit": "xe 4m3", "factor": 4.0},
        {"product_name": "Gạch ống 8x8x18 Tuynel", "unit": "thiên", "factor": 1000.0},
        {"product_name": "Gạch thẻ đặc 4x8x18", "unit": "thiên", "factor": 1000.0},
        {"product_name": "Băng keo điện Nano 20 yard", "unit": "cây", "factor": 10.0},
        {"product_name": "Lưới B40 mạ kẽm khổ 1.5m", "unit": "cuộn 10m", "factor": 10.0},
        {"product_name": "Ngói Đồng Nai 22 viên/m2", "unit": "thiên", "factor": 1000.0},
        {"product_name": "Bạt xanh cam khổ 4m", "unit": "cuộn 4x50m", "factor": 200.0}
    ]
    units_rows = []
    for cd in conversion_data:
        p_code = None
        if not products_df.empty:
            match = products_df[products_df["product_name"] == cd["product_name"]]
            if not match.empty:
                p_code = match.iloc[0]["product_code"]
        units_rows.append({
            "product_code": p_code,
            "product_name": cd["product_name"],
            "unit": cd["unit"],
            "factor": cd["factor"],
            "price": np.nan
        })
    units_df = pd.DataFrame(units_rows) if units_rows else pd.DataFrame(columns=["product_code", "product_name", "unit", "factor", "price"])

    # 3. Sales Details (So_chi_tiet_ban_hang.xlsx)
    sales_keys = [k for k in raw.keys() if "So_chi_tiet_ban_hang.xlsx" in k]
    sales_frames = []
    for k in sales_keys:
        df_sheet = table(raw, k, 3)
        if not df_sheet.empty:
            df_sheet["_src"] = k
            sales_frames.append(df_sheet)

    lines_list = []
    orders_map = {}

    status_map = {
        'đã xong': 'hoàn thành',
        'Đã giao': 'hoàn thành',
        'hủy': 'huỷ',
        'Không giao được': 'huỷ',
        'hàng trả về': 'trả hàng',
        'Trả hàng': 'trả hàng',
        'Đang xử lý': 'đang giao'
    }

    if sales_frames:
        sales_all = pd.concat(sales_frames, ignore_index=True)
        if "Mã đơn hàng" in sales_all.columns:
            sales_all = sales_all[sales_all["Mã đơn hàng"].notna() & (sales_all["Mã đơn hàng"].astype(str).str.strip() != "")]
            sales_all = sales_all[~sales_all["Mã đơn hàng"].astype(str).str.lower().str.startswith("tổng")]

        for idx, row in sales_all.iterrows():
            ord_id = str(row.get("Mã đơn hàng", "")).strip()
            if not ord_id or ord_id == "nan":
                continue

            raw_date = row.get("Ngày")
            s_yr = sheet_year(row.get("_src"))
            dt = parse_date(raw_date, default_year=s_yr)
            
            p_name = str(row.get("Tên hàng hóa", "")).strip()
            unit = str(row.get("Đơn vị tính", "")).strip()
            
            qty_raw = row.get("Số lượng")
            qty = parse_number(qty_raw) if pd.notna(qty_raw) else 1.0
            if np.isnan(qty):
                qty = 1.0

            qty_base_raw = row.get("Số lượng quy đổi")
            qty_base = parse_number(qty_base_raw) if pd.notna(qty_base_raw) else qty

            unit_price = parse_money(row.get("Đơn giá"))
            amount = parse_money(row.get("Thành tiền"))
            if pd.isna(amount) and not np.isnan(unit_price):
                amount = qty * unit_price
            elif pd.isna(amount):
                amount = 0.0

            raw_status = str(row.get("Trạng thái", "đã xong")).strip()
            status = status_map.get(raw_status, "hoàn thành")

            cust_name = str(row.get("Khách hàng", "")).strip()
            if not cust_name or cust_name == "nan" or is_walkin(cust_name):
                cust_name = None

            p_code = None
            if not products_df.empty and p_name:
                match = products_df[products_df["product_name"] == p_name]
                if not match.empty:
                    p_code = match.iloc[0]["product_code"]

            factor = qty_base / qty if qty != 0 else 1.0

            lines_list.append({
                "order_id": ord_id,
                "line_no": float(len(lines_list) + 1),
                "product_code": p_code,
                "product_name": p_name,
                "unit": unit if unit != "nan" else None,
                "qty": qty,
                "factor": factor,
                "qty_base": qty_base,
                "unit_price": unit_price,
                "line_discount": 0.0,
                "amount": amount,
                "cost_unit": np.nan,
                "is_fee": False,
                "is_topping": False,
                "imei": None
            })

            if ord_id not in orders_map:
                orders_map[ord_id] = {
                    "order_id": ord_id,
                    "order_date": dt if pd.notna(dt) else pd.NaT,
                    "status": status,
                    "customer_name": cust_name,
                    "channel": None,
                    "goods_total": 0.0,
                    "order_discount": 0.0,
                    "shipping_fee": 0.0,
                    "vat": 0.0,
                    "total_payable": 0.0,
                    "branch": None,
                    "note": None
                }
            if status in ["huỷ", "trả hàng"]:
                orders_map[ord_id]["status"] = status
            orders_map[ord_id]["goods_total"] += amount
            orders_map[ord_id]["total_payable"] += amount

    lines_df = pd.DataFrame(lines_list) if lines_list else pd.DataFrame(columns=[
        "order_id", "line_no", "product_code", "product_name", "unit", "qty",
        "factor", "qty_base", "unit_price", "line_discount", "amount",
        "cost_unit", "is_fee", "is_topping", "imei"
    ])

    if not lines_df.empty:
        lines_df = lines_df.drop_duplicates(subset=["order_id", "product_name", "unit", "qty", "amount"])

    orders_list = list(orders_map.values())
    orders_df = pd.DataFrame(orders_list) if orders_list else pd.DataFrame(columns=[
        "order_id", "order_date", "status", "customer_name", "channel",
        "goods_total", "order_discount", "shipping_fee", "vat", "total_payable", "branch", "note"
    ])

    # 4. Deliveries (Bảng kê phiếu giao hàng.xlsx)
    deliv_raw = raw.get("Bảng kê phiếu giao hàng.xlsx::Sheet1")
    deliveries_list = []
    if deliv_raw is not None:
        d_df = table(deliv_raw, "Bảng kê phiếu giao hàng.xlsx::Sheet1", 3)
        for _, row in d_df.iterrows():
            ord_id = str(row.get("Mã đơn hàng", "")).strip()
            if not ord_id or ord_id == "nan":
                continue
            d_date = parse_date(row.get("Ngày giao hàng"))
            trip_no = parse_number(row.get("Lần giao"))
            p_name = str(row.get("Tên hàng hóa", "")).strip()
            unit = str(row.get("Đơn vị tính", "")).strip()
            qty = parse_number(row.get("Số lượng giao"))
            vehicle = str(row.get("Biển số xe", "")).strip()
            driver = str(row.get("Người giao hàng", "")).strip()

            p_code = None
            if not products_df.empty and p_name:
                match = products_df[products_df["product_name"] == p_name]
                if not match.empty:
                    p_code = match.iloc[0]["product_code"]

            deliveries_list.append({
                "order_id": ord_id,
                "delivery_date": d_date if pd.notna(d_date) else pd.NaT,
                "trip_no": int(trip_no) if pd.notna(trip_no) else 1,
                "product_code": p_code,
                "product_name": p_name,
                "unit": unit if unit != "nan" else None,
                "qty": qty if pd.notna(qty) else 0.0,
                "qty_base": qty if pd.notna(qty) else 0.0,
                "vehicle": vehicle if vehicle != "nan" else None,
                "driver": driver if driver != "nan" else None
            })
    deliveries_df = pd.DataFrame(deliveries_list) if deliveries_list else pd.DataFrame(columns=[
        "order_id", "delivery_date", "trip_no", "product_code", "product_name",
        "unit", "qty", "qty_base", "vehicle", "driver"
    ])

    # 5. Debt Terms (Chi tiết công nợ theo hạn.xlsx)
    debt_raw = raw.get("Chi tiết công nợ theo hạn.xlsx::Sheet1")
    debt_terms_list = []
    if debt_raw is not None:
        dt_df = table(debt_raw, "Chi tiết công nợ theo hạn.xlsx::Sheet1", 2)
        for _, row in dt_df.iterrows():
            ord_id = str(row.get("Mã đơn hàng", "")).strip()
            if not ord_id or ord_id == "nan":
                continue
            days = parse_number(row.get("Số ngày được nợ"))
            due_date = parse_date(row.get("Hạn thanh toán"))
            debt_terms_list.append({
                "order_id": ord_id,
                "days": int(days) if pd.notna(days) else 0,
                "due_date": due_date if pd.notna(due_date) else pd.NaT
            })
    debt_terms_df = pd.DataFrame(debt_terms_list) if debt_terms_list else pd.DataFrame(columns=[
        "order_id", "days", "due_date"
    ])

    customers_df = pd.DataFrame(columns=["customer_id", "customer_name", "phone", "gender", "address", "register_date", "group"])
    payments_df = pd.DataFrame(columns=["order_id", "pay_time", "amount", "method", "customer_id", "note"])
    purchases_df = pd.DataFrame(columns=["receipt_id", "receipt_date", "supplier", "product_code", "product_name", "unit", "qty", "factor", "qty_base", "unit_cost", "amount", "cancelled", "note", "lot_id", "expiry"])
    returns_df = pd.DataFrame(columns=["order_id", "return_time", "product_code", "product_name", "qty", "qty_base", "amount", "reason"])
    stock_df = pd.DataFrame(columns=["product_code", "product_name", "qty_base", "as_of", "unit"])
    stock_moves_df = pd.DataFrame(columns=["product_code", "time", "qty_base", "kind", "doc_id", "balance"])
    lots_df = pd.DataFrame(columns=["lot_id", "product_code", "product_name", "receipt_id", "receipt_date", "expiry", "qty_base_in", "unit_cost_base"])
    lot_sales_df = pd.DataFrame(columns=["order_id", "line_no", "lot_id", "qty_base", "qty_base_returned"])
    price_history_df = pd.DataFrame(columns=["product_code", "product_name", "start_date", "price", "unit"])
    expenses_df = pd.DataFrame(columns=["date", "category", "amount", "note"])
    debts_df = pd.DataFrame(columns=["order_id", "customer_name", "date", "amount", "paid_amount", "paid_date"])
    staff_df = pd.DataFrame(columns=["staff_id", "staff_name", "aliases", "commission_pct", "start_date"])
    installments_df = pd.DataFrame(columns=["order_id", "customer_id", "due_date", "amount_due", "paid_amount", "paid_date"])
    warranty_df = pd.DataFrame(columns=["date", "order_id", "imei", "product_name", "customer_name"])
    cash_shifts_df = pd.DataFrame(columns=["date", "shift", "cash_amount"])
    suppliers_df = pd.DataFrame(columns=["supplier_id", "supplier_name"])

    return {
        "orders": orders_df,
        "lines": lines_df,
        "products": products_df,
        "units": units_df,
        "customers": customers_df,
        "payments": payments_df,
        "purchases": purchases_df,
        "returns": returns_df,
        "stock": stock_df,
        "stock_moves": stock_moves_df,
        "lots": lots_df,
        "lot_sales": lot_sales_df,
        "price_history": price_history_df,
        "expenses": expenses_df,
        "deliveries": deliveries_df,
        "debt_terms": debt_terms_df,
        "debts": debts_df,
        "staff": staff_df,
        "installments": installments_df,
        "warranty": warranty_df,
        "cash_shifts": cash_shifts_df,
        "suppliers": suppliers_df
    }
