import pandas as pd
import numpy as np
import re

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    df_don = table(raw, 'don_hang.csv', 0) if 'don_hang.csv' in raw else raw.get('don_hang.csv', pd.DataFrame())
    df_chi_tiet = table(raw, 'chi_tiet_don.csv', 0) if 'chi_tiet_don.csv' in raw else raw.get('chi_tiet_don.csv', pd.DataFrame())
    df_khach = table(raw, 'khach_hang.csv', 0) if 'khach_hang.csv' in raw else raw.get('khach_hang.csv', pd.DataFrame())
    df_san_pham = table(raw, 'san_pham.csv', 0) if 'san_pham.csv' in raw else raw.get('san_pham.csv', pd.DataFrame())
    df_tt = table(raw, 'thanh_toan.csv', 0) if 'thanh_toan.csv' in raw else raw.get('thanh_toan.csv', pd.DataFrame())

    # Customers
    customers_rows = []
    if not df_khach.empty:
        for _, r in df_khach.iterrows():
            c_id = str(r.get('ma_kh', '')).strip()
            c_name = str(r.get('Khách lẻ/sỉ', '')).strip()
            phone = str(r.get('Phone', '')).strip()
            addr = str(r.get('Addr', '')).strip()
            group = str(r.get('Nhóm', '')).strip()
            customers_rows.append({
                'customer_id': c_id if c_id and c_id.lower() != 'nan' else None,
                'customer_name': c_name if c_name and c_name.lower() != 'nan' else None,
                'phone': phone if phone and phone.lower() != 'nan' else None,
                'gender': None,
                'address': addr if addr and addr.lower() != 'nan' else None,
                'register_date': pd.NaT,
                'group': group if group and group.lower() != 'nan' else None
            })
    customers = pd.DataFrame(customers_rows)

    # Products
    products_rows = []
    units_rows = []
    if not df_san_pham.empty:
        for _, r in df_san_pham.iterrows():
            code = str(r.get('SKU', '')).strip()
            name = str(r.get('Sản phẩm', '')).strip()
            group = str(r.get('Nhom hang', '')).strip()
            base_unit = str(r.get('Đơn vị', 'ly')).strip()
            price_val = parse_money(r.get('Giá', 0))
            products_rows.append({
                'product_code': code if code and code.lower() != 'nan' else None,
                'product_name': name if name and name.lower() != 'nan' else None,
                'group': group if group and group.lower() != 'nan' else None,
                'base_unit': base_unit if base_unit and base_unit.lower() != 'nan' else 'ly',
                'cost_base': np.nan,
                'price': price_val if not pd.isna(price_val) else 0.0,
                'aliases': [],
                'is_rx': False,
                'is_goods': True,
                'active': True
            })
            units_rows.append({
                'product_code': code if code and code.lower() != 'nan' else None,
                'product_name': name if name and name.lower() != 'nan' else None,
                'unit': base_unit if base_unit and base_unit.lower() != 'nan' else 'ly',
                'factor': 1.0,
                'price': price_val if not pd.isna(price_val) else 0.0
            })
    
    extra_units = [
        {'product_code': None, 'product_name': 'Bánh croissant', 'unit': 'hộp', 'factor': 6.0, 'price': 0.0},
        {'product_code': None, 'product_name': 'Bánh tiramisu', 'unit': 'hộp', 'factor': 6.0, 'price': 0.0}
    ]
    for eu in extra_units:
        units_rows.append(eu)

    products = pd.DataFrame(products_rows)
    units = pd.DataFrame(units_rows)

    # Orders mapping status
    status_map = {
        'completed': 'hoàn thành',
        'cancelled': 'huỷ',
        'returned': 'trả hàng',
        'shipping': 'đang giao',
        'đã giao': 'hoàn thành'
    }

    payment_method_map = {
        'cash': 'tiền mặt',
        'transfer': 'chuyển khoản',
        'ewallet': 'ví điện tử',
        'cod': 'cod',
        'debt': 'ghi nợ'
    }

    orders_rows = []
    if not df_don.empty:
        cust_map = dict(zip(customers['customer_id'], customers['customer_name'])) if not customers.empty else {}
        for _, r in df_don.iterrows():
            order_id = str(r.get('Mã chứng từ', '')).strip()
            raw_status = str(r.get('Xử lý', 'completed')).strip().lower()
            status = status_map.get(raw_status, 'hoàn thành')
            
            raw_dt = r.get('NgayBan')
            order_date = parse_date(raw_dt)
            if pd.isna(order_date):
                order_date = pd.to_datetime('2025-01-01')

            cust_id = str(r.get('Số KH', '')).strip()
            if not cust_id or cust_id.lower() == 'nan':
                cust_id = None

            channel = str(r.get('Bán qua', '')).strip()
            total_bill = parse_money(r.get('Tổng bill', 0))
            
            raw_pm = str(r.get('Phương thức TT', 'cash')).strip().lower()
            payment_method = payment_method_map.get(raw_pm, 'khác')

            orders_rows.append({
                'order_id': order_id if order_id and order_id.lower() != 'nan' else None,
                'order_date': order_date.normalize(),
                'status': status,
                'customer_id': cust_id,
                'customer_name': cust_map.get(cust_id) if cust_id else None,
                'channel': channel if channel and channel.lower() != 'nan' else None,
                'payment_method': payment_method,
                'payment_raw': raw_pm,
                'goods_total': total_bill if not pd.isna(total_bill) else 0.0,
                'order_discount': 0.0,
                'voucher': 0.0,
                'points_discount': 0.0,
                'shipping_fee': 0.0,
                'trade_in': 0.0,
                'is_warranty': False,
                'vat': 0.0,
                'total_payable': total_bill if not pd.isna(total_bill) else 0.0
            })
    orders = pd.DataFrame(orders_rows)

    # Lines
    lines_rows = []
    if not df_chi_tiet.empty:
        prod_map = dict(zip(products['product_code'], products['product_name'])) if not products.empty else {}
        for _, r in df_chi_tiet.iterrows():
            order_id = str(r.get('Ma don', '')).strip()
            line_no = parse_number(r.get('Thứ tự', 1))
            product_code = str(r.get('ID SP', '')).strip()
            unit = str(r.get('Đơn vị (tính)', 'ly')).strip()
            qty = parse_number(r.get('SL', 1))
            if pd.isna(qty):
                qty = 1.0
            qty_base = parse_number(r.get('SL quy đổi', qty))
            if pd.isna(qty_base):
                qty_base = qty

            unit_price = parse_money(r.get('Giá đơn vị', 0))
            amount = parse_money(r.get('T.Tiền', 0))
            if pd.isna(amount):
                amount = qty * (unit_price if not pd.isna(unit_price) else 0.0)

            factor = 1.0
            if unit == 'hộp':
                factor = 6.0

            lines_rows.append({
                'order_id': order_id if order_id and order_id.lower() != 'nan' else None,
                'line_no': line_no if not pd.isna(line_no) else 1.0,
                'product_code': product_code if product_code and product_code.lower() != 'nan' else None,
                'product_name': prod_map.get(product_code, product_code) if product_code else None,
                'unit': unit if unit and unit.lower() != 'nan' else 'ly',
                'qty': qty,
                'factor': factor,
                'qty_base': qty_base,
                'unit_price': unit_price if not pd.isna(unit_price) else 0.0,
                'line_discount': 0.0,
                'amount': amount if not pd.isna(amount) else 0.0,
                'is_fee': False,
                'is_topping': False
            })
    lines = pd.DataFrame(lines_rows)

    # Payments
    payments_rows = []
    if not df_tt.empty:
        for _, r in df_tt.iterrows():
            order_id = str(r.get('Số HĐ', '')).strip()
            pay_time = parse_date(r.get('Thời gian thu'))
            amount = parse_money(r.get('Tiền', 0))
            method = str(r.get('Phương thức', 'cash')).strip()
            if not pd.isna(amount) and amount > 0:
                payments_rows.append({
                    'order_id': order_id if order_id and order_id.lower() != 'nan' else None,
                    'pay_time': pay_time if not pd.isna(pay_time) else pd.NaT,
                    'amount': amount,
                    'method': payment_method_map.get(method, method)
                })
    payments = pd.DataFrame(payments_rows)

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

NOTES = """
biz_111: Cafe shop sales data export (don_hang.csv, chi_tiet_don.csv, san_pham.csv, khach_hang.csv, thanh_toan.csv).
- Data covers sales transactions up to 2026-08-19.
- Orders map to don_hang.csv with order status mapped from 'Xử lý' ('completed', 'cancelled', 'returned', 'shipping').
- Lines map to chi_tiet_don.csv linked by 'Ma don'.
- Payments map to thanh_toan.csv tracking actual receipts.
- Customers and Products dictionaries loaded from khach_hang.csv and san_pham.csv.
- Unit conversions for box units explicitly set factor 6.0 for box items.
"""
