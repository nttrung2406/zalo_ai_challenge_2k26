import pandas as pd
import numpy as np
import re

def load(raw):
    # 1. Load Unit Conversions
    df_units_raw = table(raw, 'DanhSachQuyDoi.xlsx::Sheet1', 0)
    
    units = df_units_raw.rename(columns={
        'Tên sản phẩm': 'product_name',
        'Đơn vị quy đổi': 'unit',
        'Tỉ lệ quy đổi': 'factor',
        'Đơn vị cơ bản': 'base_unit'
    })
    units['factor'] = units['factor'].apply(parse_number)
    units['product_name'] = units['product_name'].str.strip()
    units['unit'] = units['unit'].str.strip()
    units['base_unit'] = units['base_unit'].str.strip()
    
    base_units_map = units.groupby('product_name')['base_unit'].first().to_dict()

    # 2. Load Sales Data
    sales_keys = [k for k in raw.keys() if 'DonHang_ChiTiet.xlsx::' in k]
    df_sales = stack(raw, sales_keys, 0)
    
    df_sales = df_sales.rename(columns={
        'Mã đơn hàng': 'order_id',
        'Ngày đặt hàng': 'order_date_raw',
        'Trạng thái đơn hàng': 'status_raw',
        'Tên khách hàng': 'customer_name',
        'Tên sản phẩm': 'product_name',
        'Số lượng sản phẩm': 'qty_raw',
        'Giá sản phẩm': 'unit_price_raw',
        'Tổng tiền': 'amount_raw',
        'Đơn vị tính': 'unit_raw'
    })
    
    df_sales = df_sales.dropna(subset=['order_id', 'product_name'])
    df_sales['product_name'] = df_sales['product_name'].str.strip()
    
    # Parse dates with sheet year context
    def parse_sales_date(row):
        yr = sheet_year(row['_src'])
        return parse_date(row['order_date_raw'], default_year=yr)

    df_sales['order_date'] = df_sales.apply(parse_sales_date, axis=1)
    
    # Map status
    status_map = {
        'Đã hoàn thành': 'hoàn thành',
        'Đã hủy': 'huỷ',
        'Đã hoàn hàng': 'trả hàng',
        'Đang giao dịch': 'đang giao'
    }
    df_sales['status'] = df_sales['status_raw'].map(status_map).fillna('hoàn thành')
    
    # Parse quantities and units
    def parse_qty_unit_row(row):
        raw_val = str(row['qty_raw'])
        qty, unit = split_qty_unit(raw_val)
        if unit is None or unit == '':
            unit = str(row['unit_raw']).strip()
        return pd.Series([qty if not np.isnan(qty) else 1.0, unit])

    df_sales[['qty', 'unit']] = df_sales.apply(parse_qty_unit_row, axis=1)
    df_sales['qty'] = df_sales['qty'].astype(float)
    
    df_sales['unit_price'] = money_series(df_sales['unit_price_raw'])
    df_sales['amount'] = money_series(df_sales['amount_raw'])
    
    # Compute line_discount if amount != qty * unit_price
    expected_amount = df_sales['qty'] * df_sales['unit_price']
    df_sales['line_discount'] = np.where(
        df_sales['amount'] < expected_amount,
        expected_amount - df_sales['amount'],
        0.0
    )
    
    # Merge with conversion table to get factors
    df_sales = df_sales.merge(
        units[['product_name', 'unit', 'factor']], 
        on=['product_name', 'unit'], 
        how='left'
    )
    
    def get_factor(row):
        if not np.isnan(row['factor']):
            return row['factor']
        b_unit = base_units_map.get(row['product_name'])
        if b_unit and row['unit'] == b_unit:
            return 1.0
        return 1.0

    df_sales['factor'] = df_sales.apply(get_factor, axis=1)
    df_sales['qty_base'] = df_sales['qty'] * df_sales['factor']
    
    # 4. Canonical Lines
    lines = df_sales[[
        'order_id', 'product_name', 'unit', 'qty', 
        'factor', 'qty_base', 'unit_price', 'line_discount', 'amount'
    ]].copy()
    
    lines = lines.drop_duplicates()

    # 5. Canonical Orders
    orders = df_sales.groupby('order_id').agg({
        'order_date': 'first',
        'status': 'first',
        'customer_name': 'first',
        'amount': 'sum'
    }).reset_index().rename(columns={
        'amount': 'total_payable'
    })
    
    orders['customer_name'] = orders['customer_name'].apply(lambda x: None if is_walkin(x) else str(x).strip())

    # 6. Canonical Products
    all_prod_names = pd.concat([
        df_sales[['product_name']],
        units[['product_name']]
    ])['product_name'].unique()
    
    products = pd.DataFrame({'product_name': all_prod_names})
    products['base_unit'] = products['product_name'].map(base_units_map)
    
    missing_base_mask = products['base_unit'].isna()
    if missing_base_mask.any():
        sales_units = df_sales.groupby('product_name')['unit'].agg(lambda x: x.value_counts().index[0] if not x.empty else None).to_dict()
        products.loc[missing_base_mask, 'base_unit'] = products.loc[missing_base_mask, 'product_name'].map(sales_units)
    
    products['is_goods'] = True

    # 7. Canonical Units (Conversions)
    units_canonical = units[['product_name', 'unit', 'factor']].copy()

    # 8. Canonical Customers
    customers = orders[['customer_name']].dropna().drop_duplicates().rename(columns={'customer_name': 'customer_name'})
    
    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units_canonical,
        'customers': customers
    }

NOTES = """
- Data covers sales from January 2025 to June 2026, split across monthly sheets in 'DonHang_ChiTiet.xlsx'.
- Order IDs are taken directly from the 'Mã đơn hàng' column.
- Status mapping: 'Đã hoàn thành' -> 'hoàn thành', 'Đã hủy' -> 'huỷ', 'Đã hoàn hàng' -> 'trả hàng', 'Đang giao dịch' -> 'đang giao'.
- Quantities are parsed from 'Số lượng sản phẩm', utilizing conversion tables and base units.
- Line discounts are derived where the recorded amount is less than qty * unit_price.
- Walk-in customers are mapped to None.
"""
