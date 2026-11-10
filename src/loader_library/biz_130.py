import pandas as pd
import numpy as np
import re

NOTES = """
Dữ liệu biz_130 bao gồm:
- Sổ chi tiết bán hàng (gồm 2 file Excel: So_chi_tiet_ban_hang_1.xlsx và So_chi_tiet_ban_hang_2.xlsx).
- Danh sách hàng hóa (Danh sách hàng hóa.xlsx).
- Khoảng thời gian dữ liệu: từ 01/02/2025 đến hết 29/08/2026.
- Quy tắc quy đổi đơn vị (được cung cấp trong README của shop):
  + Bia Tiger lon: 1 thùng = 24 lon
  + Bia Sài Gòn Special lon: 1 thùng = 24 lon
  + Coca-Cola lon: 1 thùng = 24 lon
  + Bia Tiger Bạc lon: 1 thùng = 24 lon
  + Nước suối: 1 thùng = 24 chai
  + Bia Heineken lon: 1 thùng = 24 lon
  + Bia Sài Gòn Lager chai: 1 két = 20 chai
  + 7Up lon: 1 thùng = 24 lon
- Phí phục vụ: Các đơn có dòng hàng "Phí phục vụ" được gộp vào dòng hàng tương ứng, đánh dấu is_fee=True.
- Các bảng chuẩn hóa được xuất ra: orders, lines, products, units.
- Dữ liệu không có thông tin chi tiết về khách hàng (khách vãng lai), không có bảng nhập hàng, không có dữ liệu chi phí vận hành.
- Cột payment_method đã được lược bỏ vì file không có thông tin phương thức thanh toán.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    # 1. Load products catalog
    cat_df = table(raw, 'Danh sách hàng hóa.xlsx::Sheet1', header_row=0)
    products_rows = []
    units_rows = []
    
    for _, r in cat_df.iterrows():
        p_code = str(r.get('Mã hàng hóa', '')).strip()
        p_name = str(r.get('Tên hàng hóa', '')).strip()
        group = str(r.get('Nhóm hàng hóa', '')).strip()
        base_unit = str(r.get('Đơn vị tính', '')).strip()
        cost_base = parse_money(r.get('Giá vốn'))
        
        if not p_code or not p_name:
            continue
            
        products_rows.append({
            'product_code': p_code,
            'product_name': p_name,
            'group': group if group else None,
            'base_unit': base_unit if base_unit else 'đĩa',
            'cost_base': cost_base,
            'price': np.nan,
            'aliases': [],
            'is_rx': False,
            'active_ingredient': None,
            'brand': None,
            'size_label': None,
            'is_goods': True,
            'active': True
        })
        
        units_rows.append({
            'product_code': p_code,
            'product_name': p_name,
            'unit': base_unit if base_unit else 'đĩa',
            'factor': 1.0,
            'price': np.nan
        })
        
        if any(x in p_name.lower() for x in ['bia', 'nước', '7up', 'coca']):
            big_unit = 'két' if 'két' in base_unit.lower() else 'thùng'
            factor = 20.0 if big_unit == 'két' else 24.0
            if base_unit.lower() != big_unit:
                units_rows.append({
                    'product_code': p_code,
                    'product_name': p_name,
                    'unit': big_unit,
                    'factor': factor,
                    'price': np.nan
                })

    products = pd.DataFrame(products_rows)
    units = pd.DataFrame(units_rows)

    # 2. Load sales data
    sales_raw = stack(raw, ['So_chi_tiet_ban_hang_1.xlsx::Sheet1', 'So_chi_tiet_ban_hang_2.xlsx::Sheet1'], header_row=3)
    
    if 'Tên hàng hóa' in sales_raw.columns:
        mask_sum = sales_raw['Tên hàng hóa'].astype(str).str.contains(r'TỔNG|Cộng|tổng', case=False, na=False)
        sales_raw = sales_raw[~mask_sum].copy()
    
    sales_raw = sales_raw.dropna(subset=['Mã đơn hàng', 'Ngày']).copy()
    
    orders_rows = []
    lines_rows = []
    
    def map_status(st):
        if not st or pd.isna(st):
            return 'hoàn thành'
        st_s = str(st).strip().lower()
        if 'hủy' in st_s or 'huỷ' in st_s:
            return 'huỷ'
        if 'trả' in st_s:
            return 'trả hàng'
        if 'giao' in st_s and 'đang' in st_s:
            return 'đang giao'
        return 'hoàn thành'

    grouped = sales_raw.groupby('Mã đơn hàng', sort=False)
    
    for order_id, group_df in grouped:
        first_row = group_df.iloc[0]
        order_date = parse_date(first_row.get('Ngày'))
        
        statuses = group_df['Trạng thái'].apply(map_status).tolist()
        if 'trả hàng' in statuses:
            final_status = 'trả hàng'
        elif 'huỷ' in statuses:
            final_status = 'huỷ'
        elif 'đang giao' in statuses:
            final_status = 'đang giao'
        else:
            final_status = 'hoàn thành'
            
        line_amounts = money_series(group_df['Thành tiền'])
        goods_total = float(line_amounts.sum()) if not line_amounts.isna().all() else 0.0
        
        orders_rows.append({
            'order_id': str(order_id).strip(),
            'order_date': order_date,
            'status': final_status,
            'goods_total': goods_total,
            'order_discount': 0.0,
            'voucher': 0.0,
            'points_discount': 0.0,
            'shipping_fee': 0.0,
            'trade_in': 0.0,
            'is_warranty': False,
            'vat': 0.0,
            'total_payable': goods_total,
            'paid_at_purchase': goods_total if final_status == 'hoàn thành' else 0.0,
            'revenue': goods_total if final_status in ['hoàn thành', 'đang giao'] else 0.0
        })
        
        seen_lines = set()
        line_no = 1
        for _, row in group_df.iterrows():
            p_name = str(row.get('Tên hàng hóa', '')).strip()
            unit = str(row.get('Đơn vị tính', '')).strip()
            
            qty_raw = row.get('Số lượng')
            qty = parse_number(qty_raw)
            if pd.isna(qty):
                qty = 1.0
                
            unit_price = parse_money(row.get('Đơn giá'))
            amount = parse_money(row.get('Thành tiền'))
            if pd.isna(amount) and not pd.isna(qty) and not pd.isna(unit_price):
                amount = qty * unit_price
            elif pd.isna(amount):
                amount = 0.0
                
            qty_base_raw = row.get('Số lượng quy đổi')
            qty_base = parse_number(qty_base_raw)
            if pd.isna(qty_base):
                qty_base = qty
                
            factor = qty_base / qty if qty != 0 else 1.0
            is_fee = ('phí phục vụ' in p_name.lower())
            
            line_key = (str(order_id), p_name, unit, qty, amount)
            if line_key in seen_lines:
                continue
            seen_lines.add(line_key)
            
            lines_rows.append({
                'order_id': str(order_id).strip(),
                'line_no': float(line_no),
                'product_name': p_name,
                'unit': unit if unit else 'đĩa',
                'qty': float(qty),
                'factor': float(factor),
                'qty_base': float(qty_base),
                'unit_price': float(unit_price) if not pd.isna(unit_price) else 0.0,
                'line_discount': 0.0,
                'amount': float(amount),
                'is_fee': is_fee,
                'is_topping': False,
                'im_ei': None
            })
            line_no += 1

    orders = pd.DataFrame(orders_rows)
    lines = pd.DataFrame(lines_rows)
    
    customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date', 'group'])
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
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
    installments = pd.DataFrame(columns=['order_id', 'customer_id', 'customer_name', 'due_date', 'amount_due', 'paid_amount', 'paid_date'])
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
