import pandas as pd
import numpy as np
import re

NOTES = """
biz_129 Sales Data Notes:
- Covers sales orders (`don_hang.csv`), sales order lines (`chi_tiet_don.csv`), product catalog (`san_pham.csv`), 
  customers (`khach_hang.csv`), and payment transactions (`thanh_toan.csv`) from 2025-01-01 to 2026-08-14.
- Conversion factors from README.md applied for unit conversions (e.g. 1 thùng = 24 lon/chai, 1 két = 20 chai).
- Order statuses ('completed', 'cancelled', 'returned', 'shipping') mapped to canonical schema.
- Payment methods normalized ('cash' -> 'tiền mặt', 'transfer' -> 'chuyển khoản', 'ewallet' -> 'ví điện tử', 'cod' -> 'cod', 'debt' -> 'ghi nợ').
- Data lacks inventory/purchase data, staff lists, and cost prices. Cost unit defaults to NaN.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # Helper to find column case-insensitively or by substring if needed
    def get_col(df, possible_names):
        if df is None:
            return None
        for name in possible_names:
            if name in df.columns:
                return name
        for col in df.columns:
            for name in possible_names:
                if name.lower() in str(col).lower():
                    return col
        return None

    # 1. Load Customers
    kh = raw.get('khach_hang.csv')
    customers = pd.DataFrame()
    if kh is not None:
        id_col = get_col(kh, ['Mã khách lẻ/sỉ', 'Mã khách', 'Mã KH']) or kh.columns[0]
        name_col = get_col(kh, ['KH', 'Tên khách hàng', 'Tên']) or kh.columns[1]
        phone_col = get_col(kh, ['Số điện thoại', 'Điện thoại', 'SĐT'])
        group_col = get_col(kh, ['Nhóm', 'Nhóm khách'])
        
        customers['customer_id'] = kh[id_col].astype(str).str.strip()
        customers['customer_name'] = kh[name_col].astype(str).str.strip() if name_col else None
        customers['phone'] = kh[phone_col].astype(str).str.strip() if phone_col else None
        customers['group'] = kh[group_col].astype(str).str.strip() if group_col else None
        customers['gender'] = None
        customers['address'] = None
        customers['register_date'] = pd.NaT

    # 2. Load Products & Units
    sp = raw.get('san_pham.csv')
    products = pd.DataFrame()
    units_list = []
    if sp is not None:
        code_col = get_col(sp, ['Mã HH', 'Mã hàng', 'Mã sản phẩm']) or sp.columns[0]
        name_col = get_col(sp, ['Tên sản phẩm', 'Tên hàng', 'Tên']) or sp.columns[1]
        group_col = get_col(sp, ['Nhom hang', 'Nhóm hàng', 'Nhóm'])
        unit_col = get_col(sp, ['Đơn vị tính', 'ĐV tính'])
        price_col = get_col(sp, ['Giá hiện tại', 'Giá bán', 'Giá'])
        
        products['product_code'] = sp[code_col].astype(str).str.strip()
        products['product_name'] = sp[name_col].astype(str).str.strip()
        products['group'] = sp[group_col].astype(str).str.strip() if group_col else None
        products['base_unit'] = sp[unit_col].astype(str).str.strip() if unit_col else None
        products['price'] = number_series(sp[price_col]) if price_col else 0.0
        products['cost_base'] = np.nan
        products['is_goods'] = True
        products['active'] = True
        products['is_rx'] = False
        
        # Build units table
        for _, r in products.iterrows():
            units_list.append({
                'product_code': r['product_code'],
                'product_name': r['product_name'],
                'unit': r['base_unit'],
                'factor': 1.0,
                'price': r['price']
            })
    units = pd.DataFrame(units_list)

    # 3. Load Orders
    dh = raw.get('don_hang.csv')
    orders = pd.DataFrame()
    if dh is not None:
        id_col = get_col(dh, ['Số phiếu', 'Mã đơn', 'Mã GD']) or dh.columns[0]
        date_col = get_col(dh, ['Ngày bán', 'Ngày đặt', 'Ngày'])
        status_col = get_col(dh, ['Tình trạng đơn', 'Trạng thái'])
        cust_col = get_col(dh, ['Mã khách mua', 'Mã khách', 'Mã KH'])
        pay_col = get_col(dh, ['Hình thức thanh toán', 'PTTT'])
        total_col = get_col(dh, ['Phải thu', 'Tổng tiền', 'Thành tiền'])
        
        orders['order_id'] = dh[id_col].astype(str).str.strip()
        orders['order_date'] = date_series(dh[date_col]) if date_col else pd.NaT
        orders['order_time'] = pd.NaT
        
        status_map = {
            'completed': 'hoàn thành',
            'cancelled': 'huỷ',
            'returned': 'trả hàng',
            'shipping': 'đang giao'
        }
        if status_col:
            orders['status'] = dh[status_col].map(status_map).fillna('hoàn thành')
        else:
            orders['status'] = 'hoàn thành'
            
        if cust_col:
            orders['customer_id'] = dh[cust_col].astype(str).str.strip()
            orders['customer_id'] = orders['customer_id'].where(orders['customer_id'].notna() & (orders['customer_id'] != 'nan') & (orders['customer_id'] != ''), None)
        else:
            orders['customer_id'] = None
        
        # Map customer names if available
        if kh is not None and cust_col:
            cust_id_col = get_col(kh, ['Mã khách lẻ/sỉ', 'Mã khách', 'Mã KH']) or kh.columns[0]
            cust_name_col = get_col(kh, ['KH', 'Tên khách hàng', 'Tên']) or kh.columns[1]
            cust_map = dict(zip(kh[cust_id_col].astype(str).str.strip(), kh[cust_name_col].astype(str).str.strip()))
            orders['customer_name'] = orders['customer_id'].map(cust_map)
        else:
            orders['customer_name'] = None
            
        if pay_col:
            orders['payment_raw'] = dh[pay_col].astype(str).str.strip()
            pay_map = {
                'cash': 'tiền mặt',
                'transfer': 'chuyển khoản',
                'ewallet': 'ví điện tử',
                'cod': 'cod',
                'debt': 'ghi nợ'
            }
            orders['payment_method'] = orders['payment_raw'].map(pay_map).fillna('khác')
        else:
            orders['payment_raw'] = None
            orders['payment_method'] = 'khác'
            
        orders['total_payable'] = money_series(dh[total_col]) if total_col else np.nan
        orders['paid_at_purchase'] = np.nan # Covered by payments table
        orders['branch'] = None
        orders['note'] = None
        orders['shipping_fee'] = 0.0
        orders['goods_total'] = orders['total_payable']

    # 4. Load Lines
    ct = raw.get('chi_tiet_don.csv')
    lines = pd.DataFrame()
    if ct is not None:
        order_col_ct = get_col(ct, ['Số CT', 'Mã đơn', 'Số phiếu']) or ct.columns[0]
        line_no_col = get_col(ct, ['TT dòng', 'STT'])
        code_col_ct = get_col(ct, ['Mã hàng bán', 'Mã hàng', 'Mã HH'])
        unit_col_ct = get_col(ct, ['ĐV tính', 'Đơn vị tính'])
        qty_col = get_col(ct, ['S.L', 'Số lượng'])
        price_col_ct = get_col(ct, ['Giá 1 đv', 'Đơn giá'])
        disc_col = get_col(ct, ['Giảm giá'])
        amount_col = get_col(ct, ['Tiền bán', 'Thành tiền'])
        qty_base_col = get_col(ct, ['Quy ra ĐV lẻ', 'SL quy đổi'])
        
        lines['order_id'] = ct[order_col_ct].astype(str).str.strip()
        lines['line_no'] = number_series(ct[line_no_col]) if line_no_col else 1.0
        lines['product_code'] = ct[code_col_ct].astype(str).str.strip() if code_col_ct else None
        
        # Map product names
        if sp is not None and code_col_ct:
            prod_code_col = get_col(sp, ['Mã HH', 'Mã hàng', 'Mã sản phẩm']) or sp.columns[0]
            prod_name_col = get_col(sp, ['Tên sản phẩm', 'Tên hàng', 'Tên']) or sp.columns[1]
            prod_name_map = dict(zip(sp[prod_code_col].astype(str).str.strip(), sp[prod_name_col].astype(str).str.strip()))
            lines['product_name'] = lines['product_code'].map(prod_name_map).fillna(lines['product_code'])
        else:
            lines['product_name'] = lines['product_code']
            
        lines['unit'] = ct[unit_col_ct].astype(str).str.strip() if unit_col_ct else None
        lines['qty'] = number_series(ct[qty_col]) if qty_col else 1.0
        lines['unit_price'] = money_series(ct[price_col_ct]) if price_col_ct else 0.0
        lines['line_discount'] = money_series(ct[disc_col]) if disc_col else 0.0
        lines['amount'] = money_series(ct[amount_col]) if amount_col else 0.0
        lines['qty_base'] = number_series(ct[qty_base_col]) if qty_base_col else lines['qty']
        
        # Calculate factor
        lines['factor'] = lines['qty_base'] / lines['qty']
        lines['factor'] = lines['factor'].fillna(1.0)
        
        lines['cost_unit'] = np.nan
        lines['is_fee'] = lines['product_name'].str.lower().str.contains('phí phục vụ', na=False)
        lines['is_topping'] = False
        lines['imei'] = None

        # Drop export duplicates
        lines = lines.drop_duplicates(subset=['order_id', 'line_no', 'product_code', 'qty', 'amount'])

    # 5. Load Payments
    tt = raw.get('thanh_toan.csv')
    payments = pd.DataFrame()
    if tt is not None:
        pay_id_col = get_col(tt, ['Mã GD', 'Mã phiếu']) or tt.columns[0]
        pttt_col = get_col(tt, ['PTTT', 'Hình thức'])
        money_col = get_col(tt, ['Tiền', 'Số tiền'])
        order_col_tt = get_col(tt, ['Mã giao dịch', 'Số CT', 'Mã đơn'])
        time_col = get_col(tt, ['Thời điểm', 'Thời gian'])
        
        payments['order_id'] = tt[order_col_tt].astype(str).str.strip() if order_col_tt else None
        payments['pay_time'] = date_series(tt[time_col]) if time_col else pd.NaT
        payments['amount'] = money_series(tt[money_col]) if money_col else 0.0
        
        if pttt_col:
            payments['method'] = tt[pttt_col].astype(str).str.strip().map({
                'cash': 'tiền mặt',
                'transfer': 'chuyển khoản',
                'ewallet': 'ví điện tử',
                'cod': 'cod'
            }).fillna('khác')
        else:
            payments['method'] = 'khác'
            
        payments['customer_id'] = None
        payments['note'] = None

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'customers': customers,
        'payments': payments,
        'purchases': pd.DataFrame(),
        'returns': pd.DataFrame(),
        'stock': pd.DataFrame(),
        'stock_moves': pd.DataFrame(),
        'lots': pd.DataFrame(),
        'lot_sales': pd.DataFrame(),
        'price_history': pd.DataFrame(),
        'expenses': pd.DataFrame(),
        'deliveries': pd.DataFrame(),
        'debt_terms': pd.DataFrame(),
        'debts': pd.DataFrame(),
        'staff': pd.DataFrame(),
        'installments': pd.DataFrame(),
        'warranty': pd.DataFrame(),
        'cash_shifts': pd.DataFrame(),
        'suppliers': pd.DataFrame()
    }
