import pandas as pd
import numpy as np
import re

NOTES = """
Business biz_103:
- Data source includes monthly sales detail sheets in 'DonHang_ChiTiet.xlsx' (April 2025 to July 9, 2026) and unit conversions in 'DanhSachQuyDoi.xlsx'.
- Order IDs ('Mã đơn hàng') are explicitly present. Continuation rows (where order-level fields are blank) are handled by forward-filling the order ID and then taking the first non-blank value for date, status, and customer within each order group.
- Status normalization: 'đã lấy', 'Thành công' -> 'hoàn thành'; 'hủy đơn', 'Đã hủy đơn' -> 'huỷ'; 'hàng trả về', 'Hoàn trả' -> 'trả hàng'; 'Đang giao dịch' -> 'đang giao'. Any order containing a 'trả hàng' line or status is marked as 'trả hàng'.
- Quantities are parsed from 'Số lượng sản phẩm' (e.g., '3 chai' -> 3.0). Units are taken from the same column or 'Đơn vị tính'.
- Unit conversion factors are applied from 'DanhSachQuyDoi.xlsx' to calculate 'qty_base'.
- Line discounts are calculated where unit_price * qty != amount when line_discount is implicit.
- 'total_payable' and 'goods_total' are calculated as the sum of line amounts.
- No staff, purchase, or payment method data is provided in the raw files.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    # 1. Load Unit Conversions
    units_df = pd.DataFrame(columns=['product_name', 'unit', 'factor', 'base_unit'])
    conv_key = 'DanhSachQuyDoi.xlsx::Sheet1'
    if conv_key in raw:
        df_conv = table(raw, conv_key, header_row=0)
        if not df_conv.empty:
            u_recs = []
            for _, row in df_conv.iterrows():
                p = str(row.get('Tên sản phẩm', '')).strip()
                u_big = str(row.get('Đơn vị quy đổi', '')).strip()
                f = parse_number(row.get('Tỉ lệ quy đổi', 1))
                u_base = str(row.get('Đơn vị cơ bản', '')).strip()
                if p:
                    if u_big:
                        u_recs.append({'product_name': p, 'unit': u_big, 'factor': f, 'base_unit': u_base})
                    if u_base:
                        u_recs.append({'product_name': p, 'unit': u_base, 'factor': 1.0, 'base_unit': u_base})
            units_df = pd.DataFrame(u_recs).drop_duplicates()

    factor_map = units_df.set_index(['product_name', 'unit'])['factor'].to_dict()

    # 2. Load Sales Detail Sheets
    sales_keys = [k for k in raw.keys() if 'DonHang_ChiTiet.xlsx' in k]
    frames = []
    for k in sales_keys:
        df_sheet = table(raw, k, header_row=2)
        if not df_sheet.empty:
            df_sheet['_sheet'] = k
            frames.append(df_sheet)

    if not frames:
        return {'orders': pd.DataFrame()}

    all_sales = pd.concat(frames, ignore_index=True)

    # Robust Renaming
    rename_map = {
        'Mã đơn hàng': 'order_id',
        'Ngày đặt hàng': 'order_date',
        'Trạng thái đơn hàng': 'status',
        'Tên khách hàng': 'customer_name',
        'Tên sản phẩm': 'product_name',
        'Số lượng sản phẩm': 'qty_raw',
        'Giá sản phẩm': 'unit_price',
        'Tổng tiền': 'amount',
        'Đơn vị tính': 'unit'
    }
    actual_map = {}
    for c in all_sales.columns:
        nk = norm_key(str(c))
        for raw_name, can_name in rename_map.items():
            if nk == norm_key(raw_name) and can_name not in actual_map.values():
                actual_map[c] = can_name
                break
    all_sales = all_sales.rename(columns=actual_map)
    all_sales = all_sales.loc[:, ~all_sales.columns.duplicated()]

    # Drop summary/header rows
    if 'product_name' in all_sales.columns:
        p_str = all_sales['product_name'].astype(str).str.lower()
        mask_drop = p_str.str.contains('tổng', na=False) | p_str.str.contains('cộng', na=False) | (all_sales['product_name'] == 'Tên sản phẩm')
        all_sales = all_sales[~mask_drop].copy()

    # Forward-fill order_id and handle continuation rows
    all_sales['order_id'] = all_sales['order_id'].ffill()
    all_sales = all_sales.dropna(subset=['order_id'])
    all_sales['order_id'] = all_sales['order_id'].astype(str).str.strip()

    # Parse order-level fields
    all_sales['order_date'] = date_series(all_sales['order_date'])
    all_sales['order_date'] = all_sales.groupby('order_id')['order_date'].transform('first')
    
    status_map = {
        'đã lấy': 'hoàn thành', 'thành công': 'hoàn thành', 'đã giao': 'hoàn thành',
        'hủy đơn': 'huỷ', 'đã hủy đơn': 'huỷ', 'huỷ': 'huỷ',
        'hàng trả về': 'trả hàng', 'hoàn trả': 'trả hàng', 'đã hoàn hàng': 'trả hàng', 'trả hàng': 'trả hàng',
        'đang giao dịch': 'đang giao', 'đang giao': 'đang giao', 'chưa giao': 'đang giao'
    }
    all_sales['status'] = all_sales['status'].ffill().fillna('hoàn thành').astype(str).str.lower().str.strip()
    all_sales['status'] = all_sales['status'].map(lambda x: next((v for k, v in status_map.items() if k in x), 'hoàn thành'))
    all_sales['status'] = all_sales.groupby('order_id')['status'].transform(lambda x: 'trả hàng' if (x == 'trả hàng').any() else x.iloc[0])

    all_sales['customer_name'] = all_sales.groupby('order_id')['customer_name'].transform('first')
    all_sales['customer_name'] = all_sales['customer_name'].apply(lambda x: None if is_walkin(x) else str(x).strip())

    # Parse line-level fields
    all_sales['qty_val'] = all_sales['qty_raw'].map(lambda x: split_qty_unit(x)[0] if pd.notna(x) else np.nan)
    all_sales['qty_unit'] = all_sales['qty_raw'].map(lambda x: split_qty_unit(x)[1] if pd.notna(x) else None)
    all_sales['unit'] = all_sales['qty_unit'].fillna(all_sales['unit']).fillna('').astype(str).str.strip()
    all_sales['product_name'] = all_sales['product_name'].fillna('').astype(str).str.strip()
    
    all_sales['amount'] = money_series(all_sales['amount'])
    all_sales['unit_price'] = money_series(all_sales['unit_price'])
    
    # Calculate line_discount if amount != qty * unit_price
    gross_amt = all_sales['qty_val'] * all_sales['unit_price']
    all_sales['line_discount'] = np.maximum(0.0, gross_amt - all_sales['amount'])
    # If line_discount is very small (rounding), zero it out
    all_sales.loc[all_sales['line_discount'] < 1.0, 'line_discount'] = 0.0

    # Factor lookup
    all_sales['factor'] = [factor_map.get((p, u), 1.0) for p, u in zip(all_sales['product_name'], all_sales['unit'])]
    all_sales['qty_base'] = all_sales['qty_val'] * all_sales['factor']

    # Drop duplicate lines
    all_sales = all_sales.drop_duplicates(subset=['order_id', 'product_name', 'qty_val', 'unit', 'unit_price', 'amount'])

    # 3. Final Tables
    lines = all_sales[['order_id', 'product_name', 'unit', 'qty_val', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount']].copy()
    lines = lines.rename(columns={'qty_val': 'qty'})
    lines['line_no'] = lines.groupby('order_id').cumcount() + 1
    lines = lines[['order_id', 'line_no', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount']]

    orders = all_sales.groupby('order_id').agg({
        'order_date': 'first',
        'status': 'first',
        'customer_name': 'first',
        'amount': 'sum'
    }).reset_index()
    orders = orders.rename(columns={'amount': 'total_payable'})
    orders['goods_total'] = orders['total_payable']

    products = all_sales[['product_name']].drop_duplicates()
    base_units = units_df[units_df['factor'] == 1.0].drop_duplicates(subset=['product_name'])
    products = products.merge(base_units[['product_name', 'unit']], on='product_name', how='left')
    products = products.rename(columns={'unit': 'base_unit'})
    products['is_goods'] = True
    products['active'] = True

    customers = all_sales[['customer_name']].dropna().drop_duplicates()
    customers['customer_id'] = None

    returns = all_sales[all_sales['status'] == 'trả hàng'][['order_id', 'product_name', 'qty_val', 'qty_base', 'amount']].copy()
    returns = returns.rename(columns={'qty_val': 'qty'})

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units_df,
        'customers': customers,
        'returns': returns
    }
