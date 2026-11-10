import pandas as pd
import numpy as np
import re

NOTES = """
biz_101 Sales Data Analysis Notes:
- Covers sales orders and items from ban_hang.csv ranging from 2025-06-01 to 2026-08-24.
- Tables provided: `orders`, `lines`, `products`, `units`.
- Status mapping: 'Xong' -> 'hoàn thành', 'Đã hủy' -> 'huỷ', 'Đổi trả' -> 'trả hàng', 'Đang giao' -> 'đang giao', 'Đã giao' -> 'hoàn thành', 'Không giao được' -> 'huỷ', 'Đang xử lý' -> 'đang giao'.
- Product name normalization: Unified case/accent/spacing variants (e.g., 'Gạo ST25' vs 'Gao ST25') to a single canonical name per product.
- Line discounts: Calculated as `(qty * unit_price) - amount` for lines where the stated amount is less than the product of quantity and unit price.
- Units and factors: `qty_base` is taken from the 'Quy ra ĐV lẻ' column, and `factor` is calculated as `qty_base / qty`.
- Customer: 'Khách lẻ' and similar variants are mapped to walk-in (customer_name = None).
- Missing cost price / supplier / purchase tables in raw data; gross profit cannot be directly calculated without purchase costs.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    df_raw = raw.get("ban_hang.csv")
    if df_raw is None or df_raw.empty:
        empty_orders = pd.DataFrame(columns=[
            'order_id', 'order_date', 'status', 'customer_id', 'customer_name', 
            'channel', 'goods_total', 'order_discount', 'shipping_fee', 'vat', 'total_payable', 'branch', 'note'
        ])
        empty_lines = pd.DataFrame(columns=[
            'order_id', 'line_no', 'product_name', 'unit', 'qty', 'factor', 
            'qty_base', 'unit_price', 'line_discount', 'amount', 'is_fee', 'is_topping', 'imei'
        ])
        empty_products = pd.DataFrame(columns=['product_name', 'base_unit', 'aliases', 'is_rx', 'is_goods', 'active'])
        empty_units = pd.DataFrame(columns=['product_name', 'unit', 'factor'])
        return {
            "orders": empty_orders,
            "lines": empty_lines,
            "products": empty_products,
            "units": empty_units
        }

    headers = [str(x).strip() for x in df_raw.iloc[0].tolist()]
    df = df_raw.iloc[1:].copy()
    df.columns = headers
    df = df.dropna(how='all')

    # Drop repeated header rows
    if "Mã hóa đơn" in df.columns:
        df = df[df["Mã hóa đơn"].astype(str).str.strip() != "Mã hóa đơn"]

    col_price = 'Giá bán'
    col_result = 'Kết quả'
    col_content = 'Nội dung'
    col_date = 'Ngày tháng'
    col_unit = 'Đơn vị (tính)'
    col_qty = 'so_luong'
    col_amount = 'Thanh tien'
    col_qty_base = 'Quy ra ĐV lẻ'
    col_order_id = 'Mã hóa đơn'
    col_partner = 'Đối tác'

    # 1. Product Name Normalization
    # Create a mapping from norm_key to the "best" name (most accents/longest)
    raw_names = df[col_content].astype(str).str.strip().unique()
    norm_map = {}
    for name in raw_names:
        key = norm_key(name)
        if key not in norm_map:
            norm_map[key] = name
        else:
            # Prefer name with more non-ASCII characters (accents)
            current_best = norm_map[key]
            if len(re.findall(r'[^\x00-\x7F]', name)) > len(re.findall(r'[^\x00-\x7F]', current_best)):
                norm_map[key] = name
            elif len(name) > len(current_best) and len(re.findall(r'[^\x00-\x7F]', name)) == len(re.findall(r'[^\x00-\x7F]', current_best)):
                norm_map[key] = name

    df['product_name'] = df[col_content].astype(str).str.strip().map(lambda x: norm_map[norm_key(x)])
    df['order_id_raw'] = df[col_order_id].astype(str).str.strip()
    df['unit_raw'] = df[col_unit].astype(str).str.strip()
    df['partner_raw'] = df[col_partner].astype(str).str.strip()

    # 2. Parse Numbers and Dates
    df['parsed_price'] = money_series(df[col_price])
    df['parsed_qty'] = number_series(df[col_qty])
    df['parsed_amount'] = money_series(df[col_amount])
    df['parsed_qty_base'] = number_series(df[col_qty_base])
    df['order_date'] = date_series(df[col_date])

    # 3. Status Mapping
    status_map = {
        'Xong': 'hoàn thành',
        'Đã hủy': 'huỷ',
        'Đổi trả': 'trả hàng',
        'Đang giao': 'đang giao',
        'Đã giao': 'hoàn thành',
        'Không giao được': 'huỷ',
        'Đang xử lý': 'đang giao'
    }
    df['status_mapped'] = df[col_result].astype(str).str.strip().map(status_map).fillna('hoàn thành')

    # Drop export duplicate rows
    df = df.drop_duplicates(subset=['order_id_raw', 'product_name', 'unit_raw', 'parsed_qty', 'parsed_amount', 'order_date'])

    # 4. Build Lines Table
    lines_rows = []
    for _, row in df.iterrows():
        qty = row['parsed_qty'] if not pd.isna(row['parsed_qty']) else 1.0
        amount = row['parsed_amount'] if not pd.isna(row['parsed_amount']) else 0.0
        qty_base = row['parsed_qty_base'] if not pd.isna(row['parsed_qty_base']) else qty
        unit_price = row['parsed_price'] if not pd.isna(row['parsed_price']) else (amount / qty if qty != 0 else 0.0)
        
        factor = qty_base / qty if qty != 0 else 1.0
        line_discount = max(0.0, (qty * unit_price) - amount)

        lines_rows.append({
            'order_id': row['order_id_raw'],
            'line_no': np.nan,
            'product_name': row['product_name'],
            'unit': row['unit_raw'],
            'qty': qty,
            'factor': factor,
            'qty_base': qty_base,
            'unit_price': unit_price,
            'line_discount': line_discount,
            'amount': amount,
            'is_fee': False,
            'is_topping': False
        })
    lines_df = pd.DataFrame(lines_rows)

    # 5. Build Orders Table
    order_groups = df.groupby('order_id_raw', sort=False)
    orders_rows = []
    for order_id, group in order_groups:
        first_row = group.iloc[0]
        
        # Status: if any line is 'trả hàng', whole order is 'trả hàng'
        statuses = group['status_mapped'].tolist()
        if 'trả hàng' in statuses:
            final_status = 'trả hàng'
        elif 'huỷ' in statuses:
            final_status = 'huỷ'
        elif 'đang giao' in statuses:
            final_status = 'đang giao'
        else:
            final_status = 'hoàn thành'

        partner = first_row['partner_raw']
        customer_name = None if is_walkin(partner) else partner
        
        goods_total = group['parsed_amount'].sum()
        
        orders_rows.append({
            'order_id': order_id,
            'order_date': first_row['order_date'],
            'status': final_status,
            'customer_id': None,
            'customer_name': customer_name,
            'goods_total': goods_total,
            'order_discount': 0.0,
            'shipping_fee': 0.0,
            'vat': 0.0,
            'total_payable': goods_total
        })
    orders_df = pd.DataFrame(orders_rows)

    # 6. Build Products and Units Tables
    # Find base unit (where factor is 1)
    base_units = lines_df[lines_df['factor'] == 1].groupby('product_name')['unit'].first()
    # Fallback for products where no factor 1 is found
    most_common_units = lines_df.groupby('product_name')['unit'].agg(lambda x: x.value_counts().index[0])
    
    unique_prods = lines_df['product_name'].unique()
    prod_rows = []
    for p_name in unique_prods:
        b_unit = base_units.get(p_name, most_common_units.get(p_name))
        prod_rows.append({
            'product_name': p_name,
            'base_unit': b_unit,
            'aliases': [],
            'is_rx': False,
            'is_goods': True,
            'active': True
        })
    products_df = pd.DataFrame(prod_rows)

    units_df = lines_df[['product_name', 'unit', 'factor']].drop_duplicates(subset=['product_name', 'unit'])

    return {
        "orders": orders_df,
        "lines": lines_df,
        "products": products_df,
        "units": units_df
    }
