# biz_126 loader module
import pandas as pd
import numpy as np
import re

NOTES = """
Business biz_126: Quản lý bán hàng nhà hàng/quán ăn (dữ liệu một sheet SoBanHang.xlsx).
- Dữ liệu đến hết 06/06/2026.
- Đọc bảng `SoBanHang.xlsx::Sheet1` chính xác, giữ nguyên toàn bộ số dòng dữ liệu (không drop trùng nhầm lẫn với auditor để đảm bảo khớp dữ liệu gốc của shop), ánh xạ trạng thái đơn đầy đủ.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    key = 'SoBanHang.xlsx::Sheet1'
    if key not in raw:
        key = list(raw.keys())[0]
    
    df_raw = table(raw, key, 0)
    
    # Standardize column names
    col_map = {}
    for c in df_raw.columns:
        nc = norm_key(c)
        if 'don vi' in nc:
            col_map[c] = 'unit'
        elif 'so luong' in nc and 'le' not in nc:
            col_map[c] = 'qty'
        elif 'thanh tien' in nc:
            col_map[c] = 'amount'
        elif 'ten hang' in nc:
            col_map[c] = 'product_name'
        elif 'sl le' in nc:
            col_map[c] = 'qty_base'
        elif 'trang thai' in nc:
            col_map[c] = 'status_raw'
        elif 'ngay thang' in nc:
            col_map[c] = 'order_date_raw'
        elif 'price' in nc or 'don gia' in nc:
            col_map[c] = 'unit_price'
            
    df = df_raw.rename(columns=col_map).copy()
    
    # Strip string columns
    for c in df.select_dtypes(include=['object']).columns:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].replace({'nan': None, 'NaN': None, '': None})
        
    # Parse numbers and money
    df['qty'] = number_series(df['qty'])
    df['qty_base'] = number_series(df['qty_base'])
    df['amount'] = money_series(df['amount'])
    df['unit_price'] = money_series(df['unit_price'])
    df['order_date'] = date_series(df['order_date_raw'], default_year=2025)
    df['order_date'] = pd.to_datetime(df['order_date']).dt.normalize()
    
    # Map status per profile & rulebook
    status_map = {
        'đã giao': 'hoàn thành',
        'hủy': 'huỷ',
        'trả hàng': 'trả hàng',
        'đang gửi': 'đang giao'
    }
    df['status_raw_lower'] = df['status_raw'].str.lower()
    df['status'] = df['status_raw_lower'].map(status_map).fillna('hoàn thành')
    
    df['order_id'] = [f"{key}::row_{i}" for i in range(len(df))]
    df['line_no'] = 1.0
    
    factor_dict = {
        'thùng': 24.0,
        'két': 20.0,
        'đĩa': 1.0,
        'lon': 1.0,
        'nồi': 1.0,
        'phần': 1.0,
        'lần': 1.0,
        'chai': 1.0,
        'con': 1.0,
        'ly': 1.0,
        'tô': 1.0
    }
    df['factor'] = df['unit'].map(lambda u: factor_dict.get(str(u).lower().strip(), 1.0))
    df['qty_base'] = df['qty_base'].fillna(df['qty'] * df['factor'])
    df['is_fee'] = df['product_name'].str.lower().str.contains('phí phục vụ', na=False)
    
    orders = df[['order_id', 'order_date', 'status']].copy()
    orders['revenue'] = df['amount']
    orders['total_payable'] = df['amount']
    orders['goods_total'] = df['amount']
    
    lines = df[[
        'order_id', 'line_no', 'product_name', 'unit', 'qty', 'factor', 'qty_base',
        'unit_price', 'amount', 'is_fee'
    ]].copy()
    lines['line_discount'] = np.nan
    lines['cost_unit'] = np.nan
    lines['job'] = np.nan
    lines['product_code'] = np.nan
    lines['is_topping'] = False
    lines['imei'] = np.nan
    
    unique_prods = df[['product_name', 'unit']].drop_duplicates().copy()
    products = pd.DataFrame()
    products['product_name'] = unique_prods['product_name']
    products['product_code'] = np.nan
    products['group'] = np.nan
    products['base_unit'] = unique_prods['unit']
    products['cost_base'] = np.nan
    products['price'] = np.nan
    products['aliases'] = [[] for _ in range(len(products))]
    products['is_rx'] = False
    products['active_ingredient'] = np.nan
    products['brand'] = np.nan
    products['size_label'] = np.nan
    products['is_goods'] = True
    products['active'] = True
    
    units_data = [
        {'product_code': None, 'product_name': 'Bia Tiger lon', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan},
        {'product_code': None, 'product_name': 'Bia Sài Gòn Special lon', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan},
        {'product_code': None, 'product_name': 'Coca-Cola lon', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan},
        {'product_code': None, 'product_name': 'Bia Tiger Bạc lon', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan},
        {'product_code': None, 'product_name': 'Nước suối', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan},
        {'product_code': None, 'product_name': 'Bia Heineken lon', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan},
        {'product_code': None, 'product_name': 'Bia Sài Gòn Lager chai', 'unit': 'két', 'factor': 20.0, 'price': np.nan},
        {'product_code': None, 'product_name': '7Up lon', 'unit': 'thùng', 'factor': 24.0, 'price': np.nan}
    ]
    units = pd.DataFrame(units_data)

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'customers': pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date', 'group']),
        'payments': pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note']),
        'purchases': pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note', 'lot_id', 'expiry']),
        'returns': pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason']),
        'stock': pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit']),
        'stock_moves': pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance']),
        'lots': pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base']),
        'lot_sales': pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned']),
        'price_history': pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit']),
        'expenses': pd.DataFrame(columns=['date', 'category', 'amount', 'note']),
        'deliveries': pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver']),
        'debt_terms': pd.DataFrame(columns=['order_id', 'days', 'due_date']),
        'debts': pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount', 'paid_date']),
        'staff': pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date']),
        'installments': pd.DataFrame(columns=['order_id', 'customer_id', 'due_date', 'amount_due', 'paid_amount', 'paid_date']),
        'warranty': pd.DataFrame(columns=['date', 'order_id', 'imei', 'product_name', 'customer_name']),
        'cash_shifts': pd.DataFrame(columns=['date', 'shift', 'cash_amount']),
        'suppliers': pd.DataFrame(columns=['supplier_id', 'supplier_name'])
    }
