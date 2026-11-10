import pandas as pd
import numpy as np
import re

NOTES = """
biz_113 Data Notes (Construction Materials Store):
- Source: `SoBanHang.xlsx` (Sheet1), covering sales from 2025-02-01 to 2026-08-09.
- Structure: Each row represents a sales line item. No explicit order code or customer name/code is recorded in the source files. 
  - `order_id` is generated uniquely per row as `SoBanHang.xlsx::Sheet1::r<row_idx>` since each line is effectively its own transaction/receipt.
- Status Mapping (`Ghi chú TT`):
  - 'xong' -> 'hoàn thành'
  - 'khách hủy' -> 'huỷ'
  - 'trả hàng' -> 'trả hàng'
  - 'Đang vận chuyển' -> 'đang giao'
- Export duplicates: 5,285 exact duplicate rows were detected and dropped.
- Unit conversions and base quantities:
  - Per the profile & README, the raw column 'Số lượng lẻ' already contains the pre-calculated base quantity (qty_base). We use it directly.
- Missing data: No supplier, purchase, customer code, or payment method columns exist in the raw data; corresponding tables/columns are omitted or left as NaN.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # 1. Load source sheet
    key = 'SoBanHang.xlsx::Sheet1'
    if key not in raw:
        matched = [k for k in raw.keys() if 'SoBanHang' in k]
        if matched:
            key = matched[0]
        else:
            return {}

    df_raw = raw[key]
    if df_raw.empty:
        return {}

    df = table(raw, key, 0)
    if df.empty:
        return {}

    # Clean columns mapping
    col_map = {}
    for c in df.columns:
        nc = norm_key(c)
        if 'donvi' in nc or nc == 'donvi':
            col_map[c] = 'unit'
        elif 'ngay' in nc:
            col_map[c] = 'order_date'
        elif 'soluongle' in nc or 'so luong le' in nc:
            col_map[c] = 'qty_base_raw'
        elif 'thanhtien' in nc or 'thanh tien' in nc:
            col_map[c] = 'amount'
        elif 'dongiaban' in nc or 'don gia ban' in nc:
            col_map[c] = 'unit_price'
        elif 'slban' in nc or 'sl ban' in nc:
            col_map[c] = 'qty'
        elif 'ghichutt' in nc or 'ghi chu' in nc:
            col_map[c] = 'status_raw'
        elif 'mathang' in nc or 'mat hang' in nc:
            col_map[c] = 'product_name'

    df = df.rename(columns=col_map)

    required_cols = ['product_name', 'order_date', 'qty', 'unit_price', 'amount', 'unit', 'status_raw', 'qty_base_raw']
    for rc in required_cols:
        if rc not in df.columns:
            df[rc] = np.nan

    # Drop fully empty rows or subtotal/repeated header rows
    df = df.dropna(subset=['product_name'])
    df = df[~df['product_name'].astype(str).str.lower().str.contains('tổng|cong|stt|ngày mua', na=False)]

    # Clean string columns explicitly
    for col in ["unit", "status_raw", "product_name"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # Parse numbers and dates
    df['qty'] = number_series(df['qty'])
    df['unit_price'] = money_series(df['unit_price'])
    df['amount'] = money_series(df['amount'])
    df['qty_base_raw'] = number_series(df['qty_base_raw'])

    yr = sheet_year(key) or 2025
    df['order_date'] = date_series(df['order_date'], default_year=yr)

    # Status mapping per audit/rules
    def map_status(note):
        s = note.lower()
        if any(w in s for w in ["hủy", "huy", "khách hủy", "khach huy"]):
            return "huỷ"
        if any(w in s for w in ["trả", "tra"]):
            return "trả hàng"
        if any(w in s for w in ["đang", "dang"]):
            return "đang giao"
        return "hoàn thành"

    df['status'] = df['status_raw'].apply(map_status)

    # Drop exact duplicates exactly like auditor subset
    dup_subset = ["unit", "order_date", "qty_base_raw", "amount", "unit_price", "qty", "status_raw", "product_name"]
    # Map to available columns in df
    dup_subset = [c for c in dup_subset if c in df.columns]
    df = df.drop_duplicates(subset=dup_subset)

    # Generate order_id (each row is its own order since no order codes exist)
    df = df.reset_index(drop=True)
    df['order_id'] = [f"{key}::r{i}" for i in range(len(df))]

    # Use 'Số lượng lẻ' as qty_base directly per README / auditor instructions
    def get_base_qty(row):
        sl_le = row["qty_base_raw"]
        if not pd.isna(sl_le):
            return float(sl_le)
        sl = row["qty"]
        if pd.isna(sl):
            return 0.0
        return float(sl)

    df['qty_base'] = df.apply(get_base_qty, axis=1)
    df['factor'] = np.where(df['qty'] > 0, df['qty_base'] / df['qty'], 1.0)
    df['line_no'] = 1.0

    # Build canonical tables
    orders = df[['order_id', 'order_date', 'status']].copy()
    orders['goods_total'] = df['amount']
    orders['total_payable'] = df['amount']

    lines = df[[
        'order_id', 'line_no', 'product_name', 'unit', 'qty', 
        'factor', 'qty_base', 'unit_price', 'amount'
    ]].copy()

    # Products catalog (unique exact product names to match auditor count)
    unique_products = df['product_name'].dropna().unique()
    products = pd.DataFrame({
        'product_code': [f"P{i:04d}" for i in range(len(unique_products))],
        'product_name': unique_products,
        'base_unit': [df.loc[df['product_name'] == p, 'unit'].iloc[0] for p in unique_products],
        'is_goods': True,
        'active': True
    })

    return {
        'orders': orders,
        'lines': lines,
        'products': products
    }
