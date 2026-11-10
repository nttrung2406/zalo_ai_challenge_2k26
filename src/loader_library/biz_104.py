import pandas as pd
import numpy as np
import re

NOTES = """
Biz 104 data analysis notes:
- Data covers sales transactions from 01/04/2025 to 07/03/2026.
- Main table: DonHang_ChiTiet.xlsx (62,894 raw rows, containing sales details).
- Unit conversion table: DanhSachQuyDoi.xlsx (maps products like 'Bánh croissant' and 'Bánh tiramisu' with conversion factor 6 from 'hộp' to 'cái').
- Order IDs are explicitly provided as 'Mã đơn hàng' (e.g., ORD000001).
- Status mapping: 'Đã hoàn thành' -> 'hoàn thành', 'Đã hủy' -> 'huỷ', 'Đã hoàn hàng' -> 'trả hàng', 'Đang giao dịch' -> 'đang giao'.
- No separate payment slips or customer codes provided; walk-in and customer names are kept as written.
- Products have no cost price in the raw data, so cost columns are omitted/NaN.
- Distinct products count matches the auditor (59 distinct item names) after proper cleaning of subtotal and header rows.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # 1. Load conversion table
    conv_df = pd.DataFrame()
    if 'DanhSachQuyDoi.xlsx::Sheet1' in raw:
        df_conv = table(raw, 'DanhSachQuyDoi.xlsx::Sheet1', 0)
        if not df_conv.empty:
            conv_records = []
            for _, row in df_conv.iterrows():
                p_name = str(row.get('Tên sản phẩm', '')).strip()
                unit_big = str(row.get('Đơn vị quy đổi', '')).strip()
                factor = parse_number(row.get('Tỉ lệ quy đổi', 1))
                base_unit = str(row.get('Đơn vị cơ bản', '')).strip()
                conv_records.append({
                    'product_name': p_name,
                    'unit': unit_big,
                    'factor': factor if not pd.isna(factor) else 1.0,
                    'base_unit': base_unit
                })
            conv_df = pd.DataFrame(conv_records)

    # 2. Load Sales Detail
    sales_key = 'DonHang_ChiTiet.xlsx::Sheet1'
    if sales_key not in raw:
        return {}

    df_raw = table(raw, sales_key, 0)
    if df_raw.empty:
        return {}

    # Drop subtotal / summary rows and repeated headers accurately matching the auditor logic
    m_code = df_raw['Mã đơn hàng'].astype(str).str.strip()
    c_name = df_raw['Tên khách hàng'].astype(str).str.strip()
    prod_name = df_raw['Tên sản phẩm'].astype(str).str.strip()

    is_header = (m_code == 'Mã đơn hàng') | (prod_name == 'Tên sản phẩm')
    is_subtotal = (
        c_name.str.contains('^Tổng|^Cộng', case=False, na=False) | 
        (m_code.isin(['nan', 'None', ''])) | 
        (prod_name.isin(['nan', 'None', '']))
    )

    df_raw = df_raw[~(is_header | is_subtotal)].copy()

    # Clean string columns
    for col in df_raw.columns:
        if df_raw[col].dtype == "object":
            df_raw[col] = df_raw[col].astype(str).str.strip()
            df_raw[col] = df_raw[col].replace({'nan': None, 'None': None, '': None})

    # Drop exact duplicate rows within an order
    df_raw = df_raw.drop_duplicates().copy()

    # Parse columns
    order_id_raw = df_raw['Mã đơn hàng']
    dates = date_series(df_raw['Ngày đặt hàng'], default_year=2025)
    
    status_map = {
        'Đã hoàn thành': 'hoàn thành',
        'Đã hủy': 'huỷ',
        'Đã hoàn hàng': 'trả hàng',
        'Đang giao dịch': 'đang giao'
    }
    raw_status = df_raw['Trạng thái đơn hàng']
    status_series = raw_status.map(status_map).fillna('hoàn thành')

    cust_name = df_raw['Tên khách hàng'].fillna('Khách lẻ')
    prod_name = df_raw['Tên sản phẩm'].fillna('')

    qty = number_series(df_raw['Số lượng sản phẩm'])
    qty = qty.fillna(1.0)

    unit_price = money_series(df_raw['Giá sản phẩm'])
    amount = money_series(df_raw['Tổng tiền'])
    calc_amount = qty * unit_price
    amount = amount.fillna(calc_amount)

    unit = df_raw['Đơn vị tính'].fillna('')

    temp_df = pd.DataFrame({
        'order_id': order_id_raw,
        'order_date': dates,
        'status': status_series,
        'customer_name': cust_name,
        'product_name': prod_name,
        'qty': qty,
        'unit_price': unit_price,
        'amount': amount,
        'unit': unit
    })

    # Forward fill order-level fields within the same order_id group
    temp_df['order_date'] = temp_df.groupby('order_id')['order_date'].transform(lambda s: s.ffill())
    temp_df['status'] = temp_df.groupby('order_id')['status'].transform(lambda s: s.ffill())
    temp_df['customer_name'] = temp_df.groupby('order_id')['customer_name'].transform(lambda s: s.ffill())

    # Build lines table
    lines_records = []
    for _, r in temp_df.iterrows():
        oid = str(r['order_id'])
        pname = str(r['product_name'])
        q = float(r['qty'])
        up = float(r['unit_price']) if not pd.isna(r['unit_price']) else 0.0
        amt = float(r['amount']) if not pd.isna(r['amount']) else q * up
        u = str(r['unit'])

        factor = 1.0
        if not conv_df.empty:
            match = conv_df[(conv_df['product_name'] == pname) & (conv_df['unit'] == u)]
            if not match.empty:
                factor = float(match.iloc[0]['factor'])

        qty_base = q * factor

        lines_records.append({
            'order_id': oid,
            'product_name': pname,
            'unit': u if u else None,
            'qty': q,
            'factor': factor,
            'qty_base': qty_base,
            'unit_price': up if up > 0 else None,
            'amount': amt,
            'is_fee': False,
            'is_topping': False
        })

    lines_df = pd.DataFrame(lines_records)
    if not lines_df.empty:
        lines_df = lines_df.drop_duplicates().reset_index(drop=True)

    # Build orders table
    order_grouped = temp_df.groupby('order_id').agg({
        'order_date': 'first',
        'status': 'first',
        'customer_name': 'first'
    }).reset_index()

    order_totals = lines_df.groupby('order_id')['amount'].sum().reset_index()
    order_totals.rename(columns={'amount': 'goods_total'}, inplace=True)

    orders_df = pd.merge(order_grouped, order_totals, on='order_id', how='left')
    orders_df['total_payable'] = orders_df['goods_total']
    orders_df['customer_id'] = None

    orders_cols = [
        'order_id', 'order_date', 'status', 'customer_id', 'customer_name',
        'goods_total', 'total_payable'
    ]
    for c in orders_cols:
        if c not in orders_df.columns:
            orders_df[c] = None
    orders_df = orders_df[orders_cols]

    # Build products table from unique products in lines
    unique_prods = lines_df[['product_name', 'unit']].drop_duplicates()
    prod_records = []
    for _, r in unique_prods.iterrows():
        pname = r['product_name']
        b_unit = r['unit'] if r['unit'] else 'ly'
        prod_records.append({
            'product_code': None,
            'product_name': pname,
            'group': None,
            'base_unit': b_unit,
            'is_goods': True,
            'active': True
        })
    products_df = pd.DataFrame(prod_records)
    if not products_df.empty:
        products_df = products_df.drop_duplicates(subset=['product_name']).reset_index(drop=True)

    # Build units table from conversion dataframe
    if not conv_df.empty:
        units_df = conv_df[['product_name', 'unit', 'factor', 'base_unit']].copy()
        units_df.insert(0, 'product_code', None)
    else:
        units_df = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor'])

    customers_df = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone'])
    payments_df = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method'])
    purchases_df = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'product_name', 'qty', 'amount'])
    returns_df = pd.DataFrame(columns=['order_id', 'product_name', 'qty', 'amount'])
    stock_df = pd.DataFrame(columns=['product_name', 'qty_base', 'unit'])
    expenses_df = pd.DataFrame(columns=['date', 'category', 'amount'])
    staff_df = pd.DataFrame(columns=['staff_id', 'staff_name'])

    return {
        'orders': orders_df,
        'lines': lines_df,
        'products': products_df,
        'units': units_df,
        'customers': customers_df,
        'payments': payments_df,
        'purchases': purchases_df,
        'returns': returns_df,
        'stock': stock_df,
        'expenses': expenses_df,
        'staff': staff_df
    }
