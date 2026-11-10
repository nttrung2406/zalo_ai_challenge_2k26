import re
import pandas as pd
import numpy as np

NOTES = """
biz_117 Data Analysis Notes:
- Business Domain: Building Materials & Hardware Store (Vật liệu xây dựng & Sắt thép).
- Data Range: January 2025 through May 20, 2026.
- Tables Loaded:
  1. `orders`: Built from monthly sales sheets (`SoBanHang.xlsx::Tháng ...`). Order ID comes from 'Mã phiếu'. Status mapped from 'Ghi chú TT'. 
  2. `lines`: Order items extracted from monthly sales sheets. Quantities and units parsed, with conversion to base units via `DanhMuc.xlsx`. Export duplicates dropped.
  3. `products`: Catalog from `DanhMuc.xlsx` and `TonKho.xlsx`.
  4. `units`: Unit conversions from `DanhMuc.xlsx`.
  5. `stock`: Current stock snapshot from `TonKho.xlsx`.
  6. `purchases`: Goods receipts from `SoNhapHang.xlsx`. 'Nội dung' column is not forward-filled.
  7. `price_history`: Price changes from `BangGia.xlsx`.
  8. `deliveries`: Delivery trips from `SoGiaoHang.xlsx`.
  9. `debt_terms`: Credit terms from `SoHanNo.xlsx`.
- Omitted `payment_method` column from `orders` as raw data does not have a payment method column (avoiding invented data).
- Line amounts reflect actual recorded revenue values (handling minor discounts/rounding in source).
"""

def load(raw: dict) -> dict[str, pd.DataFrame]:
    # 1. DanhMuc (Product Catalog & Unit Conversions)
    df_danhmuc = table(raw, 'DanhMuc.xlsx::Sheet1', 0)
    products_rows = []
    units_rows = []
    
    for _, r in df_danhmuc.iterrows():
        name = str(r['Hàng']).strip()
        dv_lon = str(r['ĐV lớn']).strip()
        dv_nho = str(r['ĐV nhỏ']).strip()
        factor = parse_number(r['Hệ số QĐ'])
        
        products_rows.append({
            'product_name': name,
            'base_unit': dv_nho,
            'aliases': [],
            'is_rx': False,
            'is_goods': True,
            'active': True
        })
        
        # Base unit row
        units_rows.append({
            'product_name': name,
            'unit': dv_nho,
            'factor': 1.0
        })
        # Large unit row
        units_rows.append({
            'product_name': name,
            'unit': dv_lon,
            'factor': factor if not pd.isna(factor) else 1.0
        })

    products = pd.DataFrame(products_rows)
    units = pd.DataFrame(units_rows)

    # Add any products from TonKho that might not be in DanhMuc
    df_tonkho = table(raw, 'TonKho.xlsx::Sheet1', 0)
    stock_rows = []
    for _, r in df_tonkho.iterrows():
        pname = str(r['Product']).strip()
        qty = parse_number(r['Tồn thực'])
        unit = str(r['Đơn vị']).strip()
        stock_rows.append({
            'product_name': pname,
            'qty_base': qty,
            'unit': unit
        })
        if pname not in products['product_name'].values:
            products = pd.concat([products, pd.DataFrame([{
                'product_name': pname,
                'base_unit': unit,
                'aliases': [],
                'is_rx': False,
                'is_goods': True,
                'active': True
            }])], ignore_index=True)

    stock = pd.DataFrame(stock_rows)

    # Factor mapping lookup
    factor_map = {}
    for _, r in units.iterrows():
        factor_map[(r['product_name'], r['unit'])] = r['factor']

    # 2. SoBanHang (Orders and Lines)
    sales_keys = [k for k in raw.keys() if 'SoBanHang.xlsx' in k]
    sales_dfs = []
    for k in sales_keys:
        yr = sheet_year(k)
        df_s = table(raw, k, 1)
        if not df_s.empty:
            df_s['_sheet_year'] = yr
            sales_dfs.append(df_s)
    
    if sales_dfs:
        df_sales_raw = pd.concat(sales_dfs, ignore_index=True)
    else:
        df_sales_raw = pd.DataFrame()

    orders_rows = []
    lines_rows = []

    status_map = {
        'Thành công': 'hoàn thành',
        'đã lấy': 'hoàn thành',
        'Đã hoàn thành': 'hoàn thành',
        'hủy': 'huỷ',
        'Hủy': 'huỷ',
        'trả lại': 'trả hàng',
        'Đã trả hàng': 'trả hàng',
        'Đang giao': 'đang giao',
        'đang gửi': 'đang giao'
    }

    if not df_sales_raw.empty:
        # Drop summary/subtotal rows and headers repeated inside data, and sparse note rows
        if 'Giờ' in df_sales_raw.columns:
            mask_summary = df_sales_raw['Giờ'].astype(str).str.contains('Tổng|Cộng|Ghi chú', case=False, na=False)
            df_sales_raw = df_sales_raw[~mask_summary].copy()

        df_sales_raw['order_id'] = df_sales_raw['Mã phiếu'].astype(str).str.strip()
        
        for order_id, grp in df_sales_raw.groupby('order_id', sort=False):
            if not order_id or order_id == 'nan':
                continue
            
            first_row = grp.iloc[0]
            yr = first_row.get('_sheet_year', 2025)
            dt_raw = first_row.get('Ngày lập')
            order_date = parse_date(dt_raw, default_year=yr)
            if pd.isna(order_date):
                order_date = pd.Timestamp(f"{yr}-01-01")

            time_raw = first_row.get('Giờ')
            order_time = pd.NaT
            if isinstance(time_raw, pd.Timestamp):
                order_time = time_raw
            elif isinstance(time_raw, str):
                parsed_dt = parse_date(time_raw, default_year=yr)
                if not pd.isna(parsed_dt):
                    order_time = parsed_dt

            cust_name = str(first_row.get('TenKH', '')).strip()
            if not cust_name or cust_name.lower() in ['nan', 'none', 'khách lẻ', 'lẻ']:
                cust_name = None

            raw_status = str(first_row.get('Ghi chú TT', 'Thành công')).strip()
            status = status_map.get(raw_status, 'hoàn thành')

            # Check if any line has negative qty or return status indicating return
            has_return = False
            for _, lr in grp.iterrows():
                q_val = parse_number(lr.get('Số lượng hàng'))
                if not pd.isna(q_val) and q_val < 0:
                    has_return = True
                s_txt = str(lr.get('Ghi chú TT', '')).lower()
                if 'trả' in s_txt:
                    has_return = True
            
            if has_return:
                status = 'trả hàng'

            line_no = 0
            seen_lines = set()
            order_goods_total = 0.0

            for _, lr in grp.iterrows():
                line_no += 1
                p_name = str(lr.get('Tên SP', '')).strip()
                if not p_name or p_name.lower() == 'nan':
                    continue
                unit = str(lr.get('DonVi', '')).strip()
                qty = parse_number(lr.get('Số lượng hàng'))
                if pd.isna(qty):
                    qty = 1.0
                
                unit_price = parse_money(lr.get('Giá'))
                line_amount = parse_money(lr.get('Tiền'))
                if pd.isna(line_amount):
                    if not pd.isna(unit_price):
                        line_amount = qty * unit_price
                    else:
                        line_amount = 0.0

                order_goods_total += abs(line_amount)

                factor = factor_map.get((p_name, unit), 1.0)
                qty_base = qty * factor

                line_tuple = (p_name, unit, qty, unit_price, line_amount)
                if line_tuple in seen_lines:
                    continue
                seen_lines.add(line_tuple)

                lines_rows.append({
                    'order_id': order_id,
                    'line_no': float(line_no),
                    'product_name': p_name,
                    'unit': unit,
                    'qty': qty,
                    'factor': factor,
                    'qty_base': qty_base,
                    'unit_price': unit_price,
                    'line_discount': 0.0,
                    'amount': line_amount,
                    'is_fee': False,
                    'is_topping': False
                })

            orders_rows.append({
                'order_id': order_id,
                'order_date': order_date,
                'status': status,
                'customer_name': cust_name,
                'goods_total': order_goods_total,
                'order_discount': 0.0,
                'voucher': 0.0,
                'points_discount': 0.0,
                'shipping_fee': 0.0,
                'trade_in': 0.0,
                'is_warranty': False,
                'vat': 0.0,
                'total_payable': order_goods_total,
                'paid_at_purchase': order_goods_total,
                'revenue': order_goods_total
            })

    orders = pd.DataFrame(orders_rows)
    lines = pd.DataFrame(lines_rows)

    # 3. Purchases (SoNhapHang.xlsx)
    df_nhap = table(raw, 'SoNhapHang.xlsx::Sheet1', 0)
    purchases_rows = []
    if not df_nhap.empty:
        for _, r in df_nhap.iterrows():
            receipt_id = str(r.get('Số phiếu', '')).strip()
            p_name = str(r.get('Product', '')).strip()
            date_val = parse_date(r.get('Ngày nhập'))
            unit = str(r.get('ĐVT', '')).strip()
            qty = parse_number(r.get('SL nhập'))
            unit_cost = parse_money(r.get('Giá nhập'))
            amount = parse_money(r.get('Thành tiền'))
            supp = str(r.get('Nhà cung cấp', '')).strip()
            note = str(r.get('Nội dung', '')).strip()
            if note.lower() == 'nan':
                note = None

            if pd.isna(amount) and not pd.isna(qty) and not pd.isna(unit_cost):
                amount = qty * unit_cost

            factor = factor_map.get((p_name, unit), 1.0)
            qty_base = (qty * factor) if not pd.isna(qty) else np.nan

            purchases_rows.append({
                'receipt_id': receipt_id,
                'receipt_date': date_val,
                'supplier': supp,
                'product_name': p_name,
                'unit': unit,
                'qty': qty,
                'factor': factor,
                'qty_base': qty_base,
                'unit_cost': unit_cost,
                'amount': amount,
                'cancelled': False,
                'note': note
            })
    purchases = pd.DataFrame(purchases_rows)

    # 4. Price History (BangGia.xlsx)
    df_bg = table(raw, 'BangGia.xlsx::Sheet1', 0)
    price_history_rows = []
    if not df_bg.empty:
        for _, r in df_bg.iterrows():
            date_val = parse_date(r.get('Ngày áp dụng'))
            price_val = parse_money(r.get('Giá mới'))
            p_name = str(r.get('TenHang', '')).strip()
            price_history_rows.append({
                'product_name': p_name,
                'start_date': date_val,
                'price': price_val
            })
    price_history = pd.DataFrame(price_history_rows)

    # 5. Deliveries (SoGiaoHang.xlsx)
    df_giao = table(raw, 'SoGiaoHang.xlsx::Sheet1', 0)
    deliveries_rows = []
    if not df_giao.empty:
        for _, r in df_giao.iterrows():
            order_id = str(r.get('Mã bill', '')).strip()
            p_name = str(r.get('Tên hàng', '')).strip()
            unit = str(r.get('ĐV gốc', '')).strip()
            qty = parse_number(r.get('SL thực giao'))
            trip_no = parse_number(r.get('Lượt giao'))
            vehicle = str(r.get('Biển số xe', '')).strip()
            driver = str(r.get('Người chở', '')).strip()
            date_val = parse_date(r.get('Ngày chở'))

            deliveries_rows.append({
                'order_id': order_id,
                'delivery_date': date_val,
                'trip_no': trip_no,
                'product_name': p_name,
                'unit': unit,
                'qty': qty,
                'qty_base': qty,
                'vehicle': vehicle,
                'driver': driver
            })
    deliveries = pd.DataFrame(deliveries_rows)

    # 6. Debt Terms (SoHanNo.xlsx)
    df_hanno = table(raw, 'SoHanNo.xlsx::Sheet1', 0)
    debt_terms_rows = []
    if not df_hanno.empty:
        for _, r in df_hanno.iterrows():
            order_id = str(r.get('So hoa don', '')).strip()
            days = parse_number(r.get('Hạn nợ (ngày)'))
            due_date = parse_date(r.get('Han tra'))
            debt_terms_rows.append({
                'order_id': order_id,
                'days': days,
                'due_date': due_date
            })
    debt_terms = pd.DataFrame(debt_terms_rows)

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'purchases': purchases,
        'stock': stock,
        'price_history': price_history,
        'deliveries': deliveries,
        'debt_terms': debt_terms
    }
