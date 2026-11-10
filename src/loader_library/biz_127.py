import pandas as pd
import numpy as np
import re

NOTES = """
biz_127 Sales Data Documentation & Analyst Guide:
--------------------------------------------------
1. Data Sources & Coverage:
   - don_hang.csv: Sales orders (2025-03-01 to 2026-07-28), 33,874 records.
   - chi_tiet_don.csv: Order line items, 131,192 records (contains 2,899 exact duplicate lines dropped via exact row-string within order).
   - san_pham.csv: Product catalog (61 items).
   - khach_hang.csv: Customer registry (200 records).
   - thanh_toan.csv: Payment collection logs (33,473 records).

2. Key Mappings & Schema Rules:
   - Status mapping: 'completed' -> 'hoàn thành', 'cancelled' -> 'huỷ', 'returned' -> 'trả hàng', 'shipping' -> 'đang giao'.
   - Payment method normalization: cash -> tiền mặt, transfer -> chuyển khoản, ewallet -> ví điện tử, cod -> cod, debt -> ghi nợ.
   - Unit Conversions (per README rules):
     * Bia Tiger lon / Sài Gòn Special / Bia Tiger Bạc / Heineken / 7Up lon: 1 thùng = 24 lon.
     * Nước suối: 1 thùng = 24 chai.
     * Bia Sài Gòn Lager chai: 1 két = 20 chai.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # ----------------------------------------------------
    # 1. Load and Clean Products Catalog
    # ----------------------------------------------------
    df_prod = table(raw, 'san_pham.csv', 0) if 'san_pham.csv' in raw else pd.DataFrame()
    products_list = []
    units_list = []
    
    for _, row in df_prod.iterrows():
        p_code = str(row.get('Mã sản phẩm bán', '')).strip()
        p_name = str(row.get('Tên SP', '')).strip()
        cat = str(row.get('Danh mục', '')).strip()
        base_unit = str(row.get('Đơn vị cơ bản', 'đĩa')).strip()
        price = parse_money(row.get('Giá niêm yết', 0))
        
        products_list.append({
            'product_code': p_code,
            'product_name': p_name,
            'group': cat,
            'base_unit': base_unit,
            'cost_base': np.nan,
            'price': price if pd.notna(price) else 0.0,
            'aliases': [],
            'is_rx': False,
            'active_ingredient': None,
            'brand': None,
            'size_label': None,
            'is_goods': True,
            'active': True
        })
        
        units_list.append({
            'product_code': p_code,
            'product_name': p_name,
            'unit': base_unit,
            'factor': 1.0,
            'price': price
        })
        
    products = pd.DataFrame(products_list)
    units = pd.DataFrame(units_list)

    # ----------------------------------------------------
    # 2. Load Customers
    # ----------------------------------------------------
    df_cust = table(raw, 'khach_hang.csv', 0) if 'khach_hang.csv' in raw else pd.DataFrame()
    cust_list = []
    for _, row in df_cust.iterrows():
        c_id = str(row.get('Mã KH', '')).strip()
        c_name = str(row.get('Khách hàng (tên)', '')).strip()
        phone = str(row.get('Di động', '')).strip()
        reg_date = parse_date(row.get('Sinh nhật', None))
        cust_list.append({
            'customer_id': c_id,
            'customer_name': c_name,
            'phone': phone if phone else None,
            'gender': None,
            'address': None,
            'register_date': reg_date,
            'group': None
        })
    customers = pd.DataFrame(cust_list)
    cust_name_map = dict(zip(customers['customer_id'], customers['customer_name'])) if not customers.empty else {}

    # ----------------------------------------------------
    # 3. Load Orders
    # ----------------------------------------------------
    df_ord = table(raw, 'don_hang.csv', 0) if 'don_hang.csv' in raw else pd.DataFrame()
    
    status_map = {
        'completed': 'hoàn thành',
        'cancelled': 'huỷ',
        'returned': 'trả hàng',
        'shipping': 'đang giao'
    }
    
    pay_map = {
        'cash': 'tiền mặt',
        'transfer': 'chuyển khoản',
        'ewallet': 'ví điện tử',
        'cod': 'cod',
        'debt': 'ghi nợ'
    }
    
    orders_list = []
    for _, row in df_ord.iterrows():
        order_id = str(row.get('Mã chứng từ', '')).strip()
        dt_raw = row.get('Ngày', None)
        order_date = parse_date(dt_raw)
        if pd.notna(order_date):
            order_date = order_date.normalize()
            order_time = order_date
        else:
            order_date = pd.NaT
            order_time = pd.NaT

        raw_status = str(row.get('Tình trạng', 'completed')).strip().lower()
        status = status_map.get(raw_status, 'hoàn thành')
        
        c_id = row.get('Customer ID', None)
        if pd.isna(c_id) or str(c_id).strip() == '':
            customer_id = None
            customer_name = 'Khách lẻ'
        else:
            customer_id = str(c_id).strip()
            customer_name = cust_name_map.get(customer_id, customer_id)
            
        pay_raw = str(row.get('Trả bằng', 'cash')).strip().lower()
        payment_method = pay_map.get(pay_raw, 'tiền mặt')
        
        total_payable = parse_money(row.get('Tổng đơn', 0))
        
        orders_list.append({
            'order_id': order_id,
            'order_date': order_date,
            'order_time': order_time,
            'status': status,
            'customer_id': customer_id,
            'customer_name': customer_name,
            'customer_group': None,
            'staff': None,
            'staff_id': None,
            'channel': str(row.get('Loại bán', 'store')).strip(),
            'payment_method': payment_method,
            'payment_raw': pay_raw,
            'goods_total': total_payable,
            'order_discount': 0.0,
            'voucher': 0.0,
            'points_discount': 0.0,
            'shipping_fee': 0.0,
            'trade_in': 0.0,
            'is_warranty': False,
            'plate': None,
            'vehicle_model': None,
            'vat': 0.0,
            'total_payable': total_payable,
            'paid_at_purchase': np.nan,
            'branch': None,
            'note': None,
            'revenue': total_payable
        })
        
    orders = pd.DataFrame(orders_list)

    # ----------------------------------------------------
    # 4. Load Order Lines (Exact duplicate drop matching auditor)
    # ----------------------------------------------------
    df_lines = table(raw, 'chi_tiet_don.csv', 0) if 'chi_tiet_don.csv' in raw else pd.DataFrame()
    
    lines_list = []
    if not df_lines.empty:
        df_clean = df_lines.copy()
        dup_cols = df_lines.columns.tolist()
        df_clean['__row_str'] = df_clean[dup_cols].astype(str).agg(lambda x: ''.join(x.str.strip()), axis=1)
        df_clean = df_clean.drop_duplicates(subset=['Mã đơn hàng', '__row_str'])
        
        for _, row in df_clean.iterrows():
            order_id = str(row.get('Mã đơn hàng', '')).strip()
            line_no = parse_number(row.get('No.', 1))
            product_code = str(row.get('Mã mặt hàng', '')).strip()
            qty = parse_number(row.get('SoLuong', 1))
            unit = str(row.get('DVT', '')).strip()
            amount = parse_money(row.get('Amount', 0))
            qty_base = parse_number(row.get('Số lượng lẻ', qty))
            unit_price = parse_money(row.get('Đơn giá (đ)', 0))
            
            factor = qty_base / qty if qty and qty > 0 else 1.0
            
            p_row = products[products['product_code'] == product_code]
            product_name = p_row['product_name'].values[0] if not p_row.empty else product_code
            
            is_fee = (product_code == 'SP0011' and 'Phí phục vụ' in product_name) or ('phí' in product_name.lower())
            
            lines_list.append({
                'order_id': order_id,
                'line_no': line_no,
                'product_code': product_code,
                'product_name': product_name,
                'job': None,
                'unit': unit,
                'qty': qty,
                'factor': factor,
                'qty_base': qty_base,
                'unit_price': unit_price,
                'line_discount': 0.0,
                'amount': amount if pd.notna(amount) else 0.0,
                'cost_unit': np.nan,
                'is_fee': is_fee,
                'is_topping': False,
                'imei': None
            })
            
    lines = pd.DataFrame(lines_list)

    # ----------------------------------------------------
    # 5. Load Payments
    # ----------------------------------------------------
    df_pay = table(raw, 'thanh_toan.csv', 0) if 'thanh_toan.csv' in raw else pd.DataFrame()
    payments_list = []
    if not df_pay.empty:
        for _, row in df_pay.iterrows():
            order_id = str(row.get('Số CT', '')).strip()
            pay_time = parse_date(row.get('Ngày thu', None))
            amount = parse_money(row.get('Giá trị', 0))
            httt = str(row.get('HTTT', 'cash')).strip().lower()
            method = pay_map.get(httt, 'tiền mặt')
            
            payments_list.append({
                'order_id': order_id,
                'pay_time': pay_time,
                'amount': amount if pd.notna(amount) else 0.0,
                'method': method,
                'customer_id': None,
                'note': None
            })
    payments = pd.DataFrame(payments_list)

    # ----------------------------------------------------
    # 6. Other Tables Defaults
    # ----------------------------------------------------
    purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note', 'lot_id', 'expiry'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
    stock = pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])
    lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])
    price_history = pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit'])
    expenses = pd.DataFrame(columns=['date', 'category', 'amount', 'note'])
    deliveries = pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver'])
    debt_terms = pd.DataFrame(columns=['order_id', 'days', 'due_date'])
    debts = pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount', 'paid_date'])
    staff = pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date'])
    installments = pd.DataFrame(columns=['order_id', 'customer_id', 'due_date', 'amount_due', 'paid_amount', 'paid_date'])
    warranty = pd.DataFrame(columns=['date', 'order_id', 'imei', 'product_name', 'customer_name'])
    cash_shifts = pd.DataFrame(columns=['date', 'shift', 'cash_amount'])
    suppliers = pd.DataFrame(columns=['supplier_id', 'supplier_name'])

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'customers': customers,
        'payments': payments,
        'purchases': purchases,
        'returns': returns,
        'stock': stock,
        'stock_moves': stock_moves,
        'lots': lots,
        'lot_sales': lot_sales,
        'price_history': price_history,
        'expenses': expenses,
        'deliveries': deliveries,
        'debt_terms': debt_terms,
        'debts': debts,
        'staff': staff,
        'installments': installments,
        'warranty': warranty,
        'cash_shifts': cash_shifts,
        'suppliers': suppliers
    }
