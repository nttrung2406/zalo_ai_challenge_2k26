import pandas as pd
import numpy as np
import re

NOTES = """
biz_125 Restaurant & Beverage Sales Analysis Notes:
- Covers sales records from `ban_hang.csv` spanning 2025-01-01 to 2026-05-11.
- Tables constructed: `orders`, `lines`, `products`, `units`.
- Order identifier: `Số phiếu` (e.g., 'ORD000001').
- Product Name Canonicalization:
  - Product names from raw column `Hàng bán` are normalized (collapsing whitespace, mapping case/accent variants like 'DÊ NƯỚNG' / 'Dê nướng', 'Bia  Tiger lon' / 'Bia Tiger lon' to single canonical names).
- Line items & Service Fees:
  - Service fee lines ('Phí phục vụ') are marked with `is_fee = True`. Per Rulebook §3, service fees are excluded from item catalog rankings, but included in order totals and revenue per Rulebook §1 & §3.
- Units and Base Quantities:
  - `qty` is parsed from `SL bán`.
  - `qty_base` is parsed from `Số lượng lẻ` (which already represents quantity converted to base units per README).
  - Conversion factor `factor = qty_base / qty`.
- Order Status Mapping (`Trạng thái xử lý`):
  - 'Đã hoàn thành' -> 'hoàn thành'
  - 'Huỷ đơn' -> 'huỷ'
  - 'Đã trả hàng' -> 'trả hàng'
  - 'Đang xử lý' -> 'đang giao'
  - Orders with any line marked 'trả hàng' inherit order status 'trả hàng'.
- Walk-in Customers:
  - 'Khách lẻ' mapped to `customer_name` = None.
- Products Catalog:
  - Base unit assigned per product based on the unit where conversion factor = 1.0.
  - `is_goods` = True for resold packaged drinks (units lon, chai, thùng, két), False for cooked dishes, brewed tea, and fee lines.
- Unanswerable Scope:
  - Raw data contains no cost prices, stock snapshots, customer codes, payment logs, or supplier purchase records.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    df_raw = table(raw, 'ban_hang.csv', 0)
    if df_raw.empty:
        return {
            "orders": pd.DataFrame(columns=['order_id', 'order_date', 'status', 'customer_name', 'goods_total', 'order_discount', 'shipping_fee', 'vat', 'total_payable']),
            "lines": pd.DataFrame(columns=['order_id', 'line_no', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount', 'is_fee', 'is_topping']),
            "products": pd.DataFrame(columns=['product_name', 'base_unit', 'aliases', 'is_rx', 'is_goods', 'active']),
            "units": pd.DataFrame(columns=['product_name', 'unit', 'factor'])
        }

    df = df_raw.copy()

    # Drop duplicate rows within the same order line export
    cols_check = ['Số phiếu', 'Hàng bán', 'dvt', 'SL bán', 'Số lượng lẻ', 'Giá 1 đv', 'Amount', 'Trạng thái xử lý', 'Ngày bán']
    cols_existing = [c for c in cols_check if c in df.columns]
    df = df.drop_duplicates(subset=cols_existing).copy()

    # Basic identifiers
    df['order_id'] = df['Số phiếu'].astype(str).str.strip()
    df['unit'] = df['dvt'].astype(str).str.strip()

    # Product Name Canonicalization (unify spacing, case, accent variants)
    raw_names = df['Hàng bán'].astype(str).str.strip().unique()
    name_map = {}
    for name in raw_names:
        clean = re.sub(r'\s+', ' ', name)
        nk = norm_key(clean)
        if nk not in name_map:
            name_map[nk] = clean
        else:
            curr = name_map[nk]
            clean_acc = len(re.findall(r'[^\x00-\x7F]', clean))
            curr_acc = len(re.findall(r'[^\x00-\x7F]', curr))
            if clean_acc > curr_acc:
                name_map[nk] = clean
            elif clean_acc == curr_acc and not clean.isupper() and curr.isupper():
                name_map[nk] = clean

    df['product_name'] = df['Hàng bán'].astype(str).str.strip().map(lambda x: name_map[norm_key(re.sub(r'\s+', ' ', x))])

    # Dates
    df['order_date'] = date_series(df['Ngày bán'])

    # Quantities and Amounts
    qty_s = number_series(df['SL bán']).fillna(1.0)
    qty_base_s = number_series(df['Số lượng lẻ']).fillna(qty_s)
    amount_s = money_series(df['Amount']).fillna(0.0)
    unit_price_parsed = money_series(df['Giá 1 đv'])

    df['qty'] = qty_s
    df['qty_base'] = qty_base_s
    df['amount'] = amount_s

    # Conversion factor = qty_base / qty
    calc_factor = np.where(qty_s > 0, qty_base_s / qty_s, 1.0)
    df['factor'] = pd.Series(calc_factor, index=df.index).round(4)

    # Unit price logic
    calc_unit_price = np.where(qty_s > 0, amount_s / qty_s, 0.0)
    df['unit_price'] = unit_price_parsed.fillna(pd.Series(calc_unit_price, index=df.index))

    # Line discount
    df['line_discount'] = np.maximum(0.0, df['qty'] * df['unit_price'] - df['amount']).round(2)

    # Line flags & numbering
    df['is_fee'] = (df['product_name'] == 'Phí phục vụ')
    df['is_topping'] = False
    df['line_no'] = df.groupby('order_id').cumcount() + 1.0

    # Line status mapping
    status_map = {
        'Đã hoàn thành': 'hoàn thành',
        'Huỷ đơn': 'huỷ',
        'Đã trả hàng': 'trả hàng',
        'Đang xử lý': 'đang giao'
    }
    df['status_line'] = df['Trạng thái xử lý'].astype(str).str.strip().map(status_map).fillna('hoàn thành')

    lines_cols = [
        'order_id', 'line_no', 'product_name', 'unit', 'qty', 'factor',
        'qty_base', 'unit_price', 'line_discount', 'amount', 'is_fee', 'is_topping'
    ]
    lines = df[lines_cols].copy()

    # Build `orders` table
    def resolve_status(statuses):
        s_set = set(statuses)
        if 'trả hàng' in s_set:
            return 'trả hàng'
        if 'huỷ' in s_set:
            return 'huỷ'
        if 'đang giao' in s_set:
            return 'đang giao'
        return 'hoàn thành'

    order_status = df.groupby('order_id', sort=False)['status_line'].apply(resolve_status)
    order_date = df.groupby('order_id', sort=False)['order_date'].first()

    df['cust_raw'] = df['Khách hàng (tên)'].astype(str).str.strip()
    df['customer_name'] = df['cust_raw'].apply(lambda name: None if is_walkin(name) else name)
    order_customer = df.groupby('order_id', sort=False)['customer_name'].first()

    order_goods_total = df.groupby('order_id', sort=False)['amount'].sum()

    orders = pd.DataFrame({
        'order_id': order_goods_total.index,
        'order_date': order_date.values,
        'status': order_status.values,
        'customer_name': order_customer.values,
        'goods_total': order_goods_total.values,
        'order_discount': 0.0,
        'shipping_fee': 0.0,
        'vat': 0.0,
        'total_payable': order_goods_total.values
    })

    # Build `products` table
    item_df = df[~df['is_fee']].copy()
    unique_products = item_df['product_name'].unique()

    # Base unit: unit where factor == 1.0
    factor_1_df = item_df[item_df['factor'] == 1.0]
    base_unit_map = factor_1_df.groupby('product_name')['unit'].first()

    resold_units = {'lon', 'chai', 'thùng', 'két'}

    prod_rows = []
    for p in unique_products:
        bu = base_unit_map.get(p)
        if bu is None:
            p_units = item_df[item_df['product_name'] == p]['unit']
            bu = p_units.mode().iloc[0] if not p_units.empty else 'đĩa'

        p_units_set = set(item_df[item_df['product_name'] == p]['unit'].unique())
        is_goods = bool(p_units_set.intersection(resold_units)) and ('Trà đá' not in p)

        prod_rows.append({
            'product_name': p,
            'base_unit': bu,
            'aliases': [],
            'is_rx': False,
            'is_goods': is_goods,
            'active': True
        })

    products = pd.DataFrame(prod_rows)

    # Build `units` table
    units_df = item_df[['product_name', 'unit', 'factor']].drop_duplicates()

    return {
        "orders": orders,
        "lines": lines,
        "products": products,
        "units": units_df
    }
