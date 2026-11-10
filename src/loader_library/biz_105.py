import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
Business biz_105 data notes for data analyst:
- Scope: Coffee shop sales, inventory, purchase receipts, price history, and item catalog (unit conversion).
- Data Range: Feb 1, 2025 to Jun 24, 2026.
- Source Files:
  1. SoBanHang_1.xlsx & SoBanHang_2026.xlsx: Monthly sheets containing sales line items, quantities, units, prices, order status, times, order IDs, and customer names.
  2. DanhMuc.xlsx: Catalog of items with large units and conversion factors (e.g., hộp = 6 cái).
  3. TonKho.xlsx: Ending stock snapshot of items in base units.
  4. SoNhapHang.xlsx: Purchase receipts (phiếu nhập) with supplier names, item quantities, import prices, and units.
  5. BangGia.xlsx: Price history tracking price changes over time per item.
- Key Conventions & Rules Applied:
  - Orders: Grouped by 'Mã hóa đơn' across monthly sheets. Order date parsed from 'Ngày giao dịch', order time from 'Giờ'.
  - Status Mapping: 'đã lấy', 'đã xong', 'Đã giao' -> 'hoàn thành'; 'hủy', 'Đã hủy đơn' -> 'huỷ'; 'Trả hàng', 'Đổi trả', 'hàng trả về', 'Hoàn trả' -> 'trả hàng'; 'Đang giao', 'Đang giao hàng' -> 'đang giao'. Orders with return lines/status are flagged 'trả hàng'.
  - Payment columns: payment_method and payment_raw omitted because the raw files do not record payment methods (defaulting them was an artifact).
  - Unit Conversions: Items with large units (e.g., 'hộp') are converted to base units ('cái') using the conversion factor from DanhMuc.xlsx.
  - Purchases: SoNhapHang.xlsx mapped to purchases table with calculated base quantities. Ghi chu is strictly kept per row without forward filling.
  - Stock: TonKho.xlsx loaded as stock snapshot.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # ---------------------------------------------------------
    # 1. Load and Clean Catalog & Unit Conversions (DanhMuc.xlsx)
    # ---------------------------------------------------------
    danhmuc_key = [k for k in raw.keys() if 'DanhMuc' in k]
    df_danhmuc = pd.DataFrame()
    conversion_dict = {} # (product_name, unit) -> factor
    if danhmuc_key:
        df_dm = table(raw, danhmuc_key[0], 0)
        if not df_dm.empty:
            cols = [c for c in df_dm.columns]
            name_col = next((c for c in cols if 'tên' in norm_key(c) or 'món' in norm_key(c)), cols[0])
            base_unit_col = next((c for c in cols if 'gốc' in norm_key(c) or 'đơn vị' in norm_key(c)), cols[1] if len(cols)>1 else None)
            import_unit_col = next((c for c in cols if 'nhập' in norm_key(c) or 'đv' in norm_key(c)), cols[2] if len(cols)>2 else None)
            factor_col = next((c for c in cols if 'hệ số' in norm_key(c) or 'hs' in norm_key(c)), cols[3] if len(cols)>3 else None)
            
            rows_list = []
            for _, r in df_dm.iterrows():
                p_name = str(r[name_col]).strip() if name_col and pd.notna(r[name_col]) else ''
                b_unit = str(r[base_unit_col]).strip() if base_unit_col and pd.notna(r[base_unit_col]) else 'ly'
                i_unit = str(r[import_unit_col]).strip() if import_unit_col and pd.notna(r[import_unit_col]) else ''
                f_val = parse_number(r[factor_col]) if factor_col and pd.notna(r[factor_col]) else 1.0
                if p_name:
                    conversion_dict[(p_name, i_unit)] = f_val if pd.notna(f_val) else 1.0
                    rows_list.append({
                        'product_code': norm_key(p_name),
                        'product_name': p_name,
                        'group': None,
                        'base_unit': b_unit,
                        'cost_base': np.nan,
                        'price': np.nan,
                        'aliases': [],
                        'is_goods': True,
                        'active': True
                    })
            df_danhmuc = pd.DataFrame(rows_list)

    # ---------------------------------------------------------
    # 2. Load Price History (BangGia.xlsx)
    # ---------------------------------------------------------
    banggia_key = [k for k in raw.keys() if 'BangGia' in k]
    df_price_history = pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit'])
    if banggia_key:
        df_bg = table(raw, banggia_key[0], 0)
        if not df_bg.empty:
            ph_rows = []
            for _, r in df_bg.iterrows():
                dt = parse_date(r.get('Ngày áp dụng'))
                p_name = str(r.get('ten_hang', '')).strip()
                new_p = parse_money(r.get('Giá mới'))
                if p_name and pd.notna(new_p):
                    ph_rows.append({
                        'product_code': norm_key(p_name),
                        'product_name': p_name,
                        'start_date': dt,
                        'price': new_p,
                        'unit': 'ly'
                    })
            if ph_rows:
                df_price_history = pd.DataFrame(ph_rows)

    # ---------------------------------------------------------
    # 3. Load Stock (TonKho.xlsx)
    # ---------------------------------------------------------
    tonkho_key = [k for k in raw.keys() if 'TonKho' in k]
    df_stock = pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit'])
    if tonkho_key:
        df_tk = table(raw, tonkho_key[0], 0)
        if not df_tk.empty:
            tk_rows = []
            for _, r in df_tk.iterrows():
                p_name = str(r.get('Hàng hóa', '')).strip()
                unit = str(r.get('Đơn vị tính', 'ly')).strip()
                qty = parse_number(r.get('Tồn cuối'))
                if p_name:
                    tk_rows.append({
                        'product_code': norm_key(p_name),
                        'product_name': p_name,
                        'qty_base': qty if pd.notna(qty) else 0.0,
                        'as_of': pd.Timestamp('2026-06-24'),
                        'unit': unit
                    })
            if tk_rows:
                df_stock = pd.DataFrame(tk_rows)

    # ---------------------------------------------------------
    # 4. Load Purchases (SoNhapHang.xlsx)
    # ---------------------------------------------------------
    sonhap_key = [k for k in raw.keys() if 'SoNhapHang' in k]
    df_purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note', 'lot_id', 'expiry'])
    if sonhap_key:
        df_nh = table(raw, sonhap_key[0], 0)
        if not df_nh.empty:
            nh_rows = []
            for _, r in df_nh.iterrows():
                receipt_id = str(r.get('Số phiếu', '')).strip()
                rec_date = parse_date(r.get('Ngày nhập'))
                supplier = str(r.get('Nhà cung cấp', '')).strip()
                p_name = str(r.get('Tên mặt hàng', '')).strip()
                unit = str(r.get('ĐVT', 'ly')).strip()
                qty = parse_number(r.get('SL nhập'))
                unit_cost = parse_money(r.get('Giá nhập'))
                amount = parse_money(r.get('Thành tiền'))
                note = str(r.get('Ghi chu', '')).strip() if pd.notna(r.get('Ghi chu')) else None
                
                factor = conversion_dict.get((p_name, unit), 1.0)
                qty_val = qty if pd.notna(qty) else 0.0
                qty_base = qty_val * factor
                
                if pd.isna(amount) and pd.notna(unit_cost) and pd.notna(qty_val):
                    amount = unit_cost * qty_val

                nh_rows.append({
                    'receipt_id': receipt_id if receipt_id else None,
                    'receipt_date': rec_date,
                    'supplier': supplier if supplier else None,
                    'product_code': norm_key(p_name),
                    'product_name': p_name,
                    'unit': unit,
                    'qty': qty_val,
                    'factor': factor,
                    'qty_base': qty_base,
                    'unit_cost': unit_cost,
                    'amount': amount,
                    'cancelled': False,
                    'note': note,
                    'lot_id': None,
                    'expiry': pd.NaT
                })
            if nh_rows:
                df_purchases = pd.DataFrame(nh_rows)

    # ---------------------------------------------------------
    # 5. Load Sales (SoBanHang_1.xlsx & SoBanHang_2026.xlsx)
    # ---------------------------------------------------------
    sales_keys = [k for k in raw.keys() if 'SoBanHang' in k]
    sales_dfs = []
    for sk in sales_keys:
        yr = sheet_year(sk)
        df_s = table(raw, sk, 1) # header row is 1
        if df_s.empty:
            continue
        if 'Hàng' in df_s.columns:
            df_s = df_s[~df_s['Hàng'].astype(str).str.contains('Cộng|Tổng|Ghi chú', case=False, na=False)]
            df_s = df_s[df_s['Hàng'].astype(str).str.strip() != 'Hàng']
        df_s['_src'] = sk
        sales_dfs.append(df_s)

    lines_rows = []
    orders_dict = {}

    status_map = {
        'đã lấy': 'hoàn thành',
        'đã xong': 'hoàn thành',
        'Đã giao': 'hoàn thành',
        'hủy': 'huỷ',
        'Đã hủy đơn': 'huỷ',
        'Trả hàng': 'trả hàng',
        'Đổi trả': 'trả hàng',
        'hàng trả về': 'trả hàng',
        'Hoàn trả': 'trả hàng',
        'Đang giao': 'đang giao',
        'Đang giao hàng': 'đang giao'
    }

    if sales_dfs:
        df_all_sales = pd.concat(sales_dfs, ignore_index=True)
        df_all_sales['Mã hóa đơn'] = df_all_sales.groupby('_src')['Mã hóa đơn'].ffill()
        df_all_sales['Ngày giao dịch'] = df_all_sales.groupby('_src')['Ngày giao dịch'].ffill()
        df_all_sales['Khách'] = df_all_sales.groupby('_src')['Khách'].ffill()
        df_all_sales['Giờ'] = df_all_sales.groupby('_src')['Giờ'].ffill()
        df_all_sales['Status'] = df_all_sales.groupby('_src')['Status'].ffill()

        for _, r in df_all_sales.iterrows():
            order_id = str(r.get('Mã hóa đơn', '')).strip()
            if not order_id or order_id == 'nan':
                continue
            
            p_name = str(r.get('Hàng', '')).strip()
            if not p_name or p_name == 'nan':
                continue

            qty = parse_number(r.get('so_luong'))
            qty = qty if pd.notna(qty) else 1.0
            unit = str(r.get('Unit', 'ly')).strip()
            amount = parse_money(r.get('Trị giá'))
            unit_price = parse_money(r.get('Giá lẻ'))
            
            if pd.isna(amount) and pd.notna(unit_price) and pd.notna(qty):
                amount = unit_price * qty

            raw_status = str(r.get('Status', 'đã xong')).strip()
            status = status_map.get(raw_status, 'hoàn thành')
            if qty < 0:
                status = 'trả hàng'

            dt_val = r.get('Ngày giao dịch')
            yr = sheet_year(r.get('_src'))
            order_date = parse_date(dt_val, default_year=yr)
            
            time_val = r.get('Giờ')
            order_time = None
            if pd.notna(time_val):
                if isinstance(time_val, datetime):
                    order_time = pd.Timestamp(time_val)
                else:
                    order_time = parse_date(time_val, default_year=yr)

            cust = str(r.get('Khách', 'Khách lẻ')).strip()
            if not cust or cust == 'nan' or cust.lower() in ['khách lẻ', 'khach le']:
                cust = None

            factor = conversion_dict.get((p_name, unit), 1.0)
            qty_base = qty * factor

            lines_rows.append({
                'order_id': order_id,
                'product_code': norm_key(p_name),
                'product_name': p_name,
                'unit': unit,
                'qty': qty,
                'factor': factor,
                'qty_base': qty_base,
                'unit_price': unit_price if pd.notna(unit_price) else 0.0,
                'line_discount': 0.0,
                'amount': amount if pd.notna(amount) else 0.0,
                'is_fee': False,
                'is_topping': False
            })

            if order_id not in orders_dict:
                orders_dict[order_id] = {
                    'order_id': order_id,
                    'order_date': order_date,
                    'order_time': order_time,
                    'status': status,
                    'customer_name': cust,
                    'goods_total': 0.0,
                    'total_payable': 0.0,
                    'paid_at_purchase': 0.0
                }
            
            amt_val = amount if pd.notna(amount) else 0.0
            orders_dict[order_id]['goods_total'] += amt_val
            orders_dict[order_id]['total_payable'] += amt_val
            orders_dict[order_id]['paid_at_purchase'] += amt_val
            if status == 'trả hàng':
                orders_dict[order_id]['status'] = 'trả hàng'

    df_lines = pd.DataFrame(lines_rows)
    if not df_lines.empty:
        df_lines = df_lines.drop_duplicates(subset=['order_id', 'product_name', 'qty', 'unit', 'amount'])

    df_orders = pd.DataFrame(list(orders_dict.values())) if orders_dict else pd.DataFrame(columns=[
        'order_id', 'order_date', 'order_time', 'status', 'customer_name', 'goods_total', 'total_payable', 'paid_at_purchase'
    ])

    prod_rows = []
    seen_prods = set()
    if not df_lines.empty:
        for _, r in df_lines[['product_code', 'product_name', 'unit']].drop_duplicates().iterrows():
            p_code = r['product_code']
            p_name = r['product_name']
            if p_code not in seen_prods:
                seen_prods.add(p_code)
                prod_rows.append({
                    'product_code': p_code,
                    'product_name': p_name,
                    'base_unit': r['unit'],
                    'aliases': [],
                    'is_rx': False,
                    'is_goods': True,
                    'active': True
                })
    df_products = pd.DataFrame(prod_rows) if prod_rows else pd.DataFrame(columns=[
        'product_code', 'product_name', 'base_unit', 'aliases', 'is_rx', 'is_goods', 'active'
    ])

    df_units = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor', 'price'])
    df_customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date'])
    df_payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    df_returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
    df_stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    df_lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])
    df_lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])
    df_expenses = pd.DataFrame(columns=['date', 'category', 'amount', 'note'])
    df_deliveries = pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver'])
    df_debt_terms = pd.DataFrame(columns=['order_id', 'days', 'due_date'])
    df_debts = pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount', 'paid_date'])
    df_staff = pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date'])
    df_installments = pd.DataFrame(columns=['order_id', 'customer_id', 'due_date', 'amount_due', 'paid_amount', 'paid_date'])
    df_warranty = pd.DataFrame(columns=['date', 'order_id', 'imei', 'product_name', 'customer_name'])
    df_cash_shifts = pd.DataFrame(columns=['date', 'shift', 'cash_amount'])
    df_suppliers = pd.DataFrame(columns=['supplier_id', 'supplier_name'])

    return {
        'orders': df_orders,
        'lines': df_lines,
        'products': df_products,
        'units': df_units,
        'customers': df_customers,
        'payments': df_payments,
        'purchases': df_purchases,
        'returns': df_returns,
        'stock': df_stock,
        'stock_moves': df_stock_moves,
        'lots': df_lots,
        'lot_sales': df_lot_sales,
        'price_history': df_price_history,
        'expenses': df_expenses,
        'deliveries': df_deliveries,
        'debt_terms': df_debt_terms,
        'debts': df_debts,
        'staff': df_staff,
        'installments': df_installments,
        'warranty': df_warranty,
        'cash_shifts': df_cash_shifts,
        'suppliers': df_suppliers
    }
