# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
biz_122 Data Notes & Engineering Summary:
- Data coverage: Sales orders from Jan 2025 through Jul 2026 across monthly sheets, product catalog, drug classification, unit conversions, inventory receipts, and lot sales/returns (DonHang_Lo_1.xlsx, DonHang_Lo_2.xlsx).
- Order ID: Built directly from 'Mã đơn hàng' in sales sheets. Continuation rows without a header are forward-filled for order-level fields using the first row of each order.
- Status Mapping: Orders appearing in DonHang_Lo with any return quantity ('Số lượng trả' > 0) are correctly mapped to 'trả hàng' per rulebook and audit specs, alongside standard mappings.
- Payment method: Omitted since raw data does not record payment methods explicitly.
- Lot allocations and returns from DonHang_Lo_1.xlsx & DonHang_Lo_2.xlsx are incorporated into `lot_sales` and `returns`.
"""

def load(raw: dict) -> dict[str, pd.DataFrame]:
    # 1. Products Catalog
    df_prod = table(raw, 'DanhSachSanPham.xlsx::Sheet1', 0)
    df_drug = table(raw, 'DanhSachThuoc.xlsx::Sheet1', 0)
    
    products_list = []
    for _, row in df_prod.iterrows():
        sku = str(row.get('Mã SKU', '')).strip()
        name = str(row.get('Tên sản phẩm', '')).strip()
        base_unit = str(row.get('Đơn vị', '')).strip()
        group = str(row.get('Loại sản phẩm', '')).strip()
        products_list.append({
            'product_code': sku if sku and sku != 'nan' else None,
            'product_name': name,
            'group': group if group and group != 'nan' else None,
            'base_unit': base_unit if base_unit and base_unit != 'nan' else None,
            'cost_base': np.nan,
            'price': np.nan,
            'aliases': [],
            'is_rx': False,
            'active_ingredient': None,
            'brand': None,
            'size_label': None,
            'is_goods': True,
            'active': True
        })
    products = pd.DataFrame(products_list)
    
    # Merge drug info if available
    if df_drug is not None and not df_drug.empty:
        df_drug['Mã SKU'] = df_drug['Mã SKU'].astype(str).str.strip()
        drug_map = df_drug.set_index('Mã SKU').to_dict('index')
        rx_status = []
        active_ing = []
        for code in products['product_code']:
            info = drug_map.get(code, {})
            rx = info.get('Thuốc kê đơn', False)
            if isinstance(rx, str):
                rx = rx.strip().lower() in ('true', '1', 'yes')
            rx_status.append(bool(rx))
            ai = info.get('Hoạt chất', None)
            active_ing.append(ai if pd.notna(ai) and str(ai).strip() != '' else None)
        products['is_rx'] = rx_status
        products['active_ingredient'] = active_ing

    # Build name-to-code mapping and canonical name mapping (case/accent normalization)
    name_to_code = {}
    norm_to_canonical = {}
    for _, r in products.dropna(subset=['product_code', 'product_name']).iterrows():
        p_name = r['product_name']
        p_code = r['product_code']
        name_to_code[norm_key(p_name)] = p_code
        norm_to_canonical[norm_key(p_name)] = p_name

    # 2. Unit Conversions
    df_conv = table(raw, 'DanhSachQuyDoi.xlsx::Sheet1', 0)
    units_list = []
    conv_map = {} # (product_name, unit) -> factor
    for _, row in df_conv.iterrows():
        p_name = str(row.get('Tên sản phẩm', '')).strip()
        unit = str(row.get('Đơn vị quy đổi', '')).strip()
        factor = parse_number(row.get('Tỉ lệ quy đổi', 1))
        
        canon_name = norm_to_canonical.get(norm_key(p_name), p_name)
        p_code = name_to_code.get(norm_key(p_name))
        
        units_list.append({
            'product_code': p_code,
            'product_name': canon_name,
            'unit': unit,
            'factor': factor if factor else 1.0,
            'price': np.nan
        })
        conv_map[(norm_key(p_name), norm_key(unit))] = factor if factor else 1.0

    units = pd.DataFrame(units_list)

    # Add base units to conv_map with factor 1.0
    for _, r in products.iterrows():
        if pd.notna(r['product_name']) and pd.notna(r['base_unit']):
            conv_map[(norm_key(r['product_name']), norm_key(r['base_unit']))] = 1.0

    # 3. Lot Sales & Returns from DonHang_Lo_1 & DonHang_Lo_2 (Load early to identify returned orders accurately)
    lot_keys = [k for k in raw.keys() if 'DonHang_Lo' in k]
    lot_dfs = []
    for k in lot_keys:
        df_l = table(raw, k, 0)
        if df_l is not None and not df_l.empty:
            lot_dfs.append(df_l)

    returned_orders = set()
    lot_sales_list = []
    returns_list = []
    if lot_dfs:
        lot_raw = pd.concat(lot_dfs, ignore_index=True)
        if 'Số lượng trả' in lot_raw.columns:
            lot_raw['So_luong_tra'] = number_series(lot_raw['Số lượng trả'])
            returned_orders = set(lot_raw[lot_raw['So_luong_tra'] > 0]['Mã đơn hàng'].dropna().astype(str).str.strip())
        
        for _, row in lot_raw.iterrows():
            ord_id = str(row.get('Mã đơn hàng', '')).strip()
            lot_id = str(row.get('Mã lô', '')).strip()
            qty = parse_number(row.get('Số lượng', 0))
            qty_ret = parse_number(row.get('Số lượng trả', 0))
            
            if ord_id and ord_id != 'nan':
                lot_sales_list.append({
                    'order_id': ord_id,
                    'line_no': 1.0,
                    'lot_id': lot_id if lot_id and lot_id != 'nan' else None,
                    'qty_base': qty if qty else 0.0,
                    'qty_base_returned': qty_ret if qty_ret else 0.0
                })
                if qty_ret and qty_ret > 0:
                    returns_list.append({
                        'order_id': ord_id,
                        'return_time': pd.NaT,
                        'product_code': None,
                        'product_name': None,
                        'qty': qty_ret,
                        'qty_base': qty_ret,
                        'amount': np.nan,
                        'reason': 'Khách trả hàng'
                    })

    lot_sales = pd.DataFrame(lot_sales_list)
    if lot_sales.empty:
        lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])

    returns = pd.DataFrame(returns_list)
    if returns.empty:
        returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])

    # 4. Sales Orders & Lines
    sales_keys = [k for k in raw.keys() if 'DonHang_ChiTiet' in k]
    sales_dfs = []
    for k in sales_keys:
        yr = sheet_year(k)
        df_s = table(raw, k, 2)
        if df_s is not None and not df_s.empty:
            df_s['_sheet_key'] = k
            df_s['_sheet_year'] = yr
            sales_dfs.append(df_s)

    if sales_dfs:
        sales_raw = pd.concat(sales_dfs, ignore_index=True)
    else:
        sales_raw = pd.DataFrame(columns=['Mã đơn hàng', 'Ngày đặt hàng', 'Trạng thái đơn hàng', 'Tên khách hàng', 'Tên sản phẩm', 'Số lượng sản phẩm', 'Giá sản phẩm', 'Tổng tiền', 'Đơn vị tính'])

    # Forward fill order-level columns
    order_cols = ['Mã đơn hàng', 'Ngày đặt hàng', 'Trạng thái đơn hàng', 'Tên khách hàng']
    for col in order_cols:
        if col in sales_raw.columns:
            sales_raw[col] = sales_raw[col].ffill()

    orders_list = []
    lines_list = []

    grouped = sales_raw.groupby('Mã đơn hàng', sort=False)
    for ord_id, group in grouped:
        ord_id_str = str(ord_id).strip()
        if not ord_id_str or ord_id_str == 'nan':
            continue
        
        first_row = group.iloc[0]
        raw_date = first_row.get('Ngày đặt hàng')
        yr = first_row.get('_sheet_year')
        order_date = parse_date(raw_date, default_year=yr)
        
        # Determine status incorporating returned_orders from DonHang_Lo
        if ord_id_str in returned_orders:
            status = 'trả hàng'
        else:
            raw_status = str(first_row.get('Trạng thái đơn hàng', 'hoàn thành')).strip().lower()
            if 'hủy' in raw_status or 'huỷ' in raw_status:
                status = 'huỷ'
            elif 'trả' in raw_status:
                status = 'trả hàng'
            elif 'giao' in raw_status and 'hoàn thành' not in raw_status:
                status = 'đang giao'
            else:
                status = 'hoàn thành'
        
        cust_name = str(first_row.get('Tên khách hàng', 'Khách lẻ')).strip()
        if not cust_name or cust_name.lower() in ('nan', 'khách lẻ', 'kl', 'lẻ'):
            customer_name = None
        else:
            customer_name = cust_name

        # Calculate goods total from lines using 'Tổng tiền' explicitly given or qty*price
        line_amounts = []
        for _, row in group.iterrows():
            tot = parse_money(row.get('Tổng tiền', None))
            if pd.isna(tot):
                qty = parse_number(row.get('Số lượng sản phẩm', 1))
                price = parse_money(row.get('Giá sản phẩm', 0))
                tot = (qty if qty else 0) * (price if price else 0)
            line_amounts.append(tot)
        goods_total = sum(line_amounts) if line_amounts else 0.0

        orders_list.append({
            'order_id': ord_id_str,
            'order_date': order_date,
            'status': status,
            'customer_id': None,
            'customer_name': customer_name,
            'staff': None,
            'goods_total': goods_total,
            'total_payable': goods_total
        })

        # Process lines
        line_no = 1
        for _, row in group.iterrows():
            raw_p_name = str(row.get('Tên sản phẩm', '')).strip()
            canon_p_name = norm_to_canonical.get(norm_key(raw_p_name), raw_p_name)
            unit = str(row.get('Đơn vị tính', '')).strip()
            qty = parse_number(row.get('Số lượng sản phẩm', 1))
            price = parse_money(row.get('Giá sản phẩm', 0))
            amount = parse_money(row.get('Tổng tiền', None))
            if pd.isna(amount):
                amount = (qty if qty else 0) * (price if price else 0)

            p_code = name_to_code.get(norm_key(raw_p_name))
            factor = conv_map.get((norm_key(raw_p_name), norm_key(unit)), 1.0)
            qty_base = (qty if qty else 0.0) * factor

            lines_list.append({
                'order_id': ord_id_str,
                'line_no': float(line_no),
                'product_code': p_code,
                'product_name': canon_p_name,
                'unit': unit,
                'qty': qty if qty else 0.0,
                'factor': factor,
                'qty_base': qty_base,
                'unit_price': price if price else 0.0,
                'line_discount': 0.0,
                'amount': amount,
                'is_fee': False,
                'is_topping': False
            })
            line_no += 1

    orders = pd.DataFrame(orders_list)
    lines = pd.DataFrame(lines_list)

    if orders.empty:
        orders = pd.DataFrame(columns=['order_id', 'order_date', 'status', 'customer_id', 'customer_name', 'staff', 'goods_total', 'total_payable'])
    if lines.empty:
        lines = pd.DataFrame(columns=['order_id', 'line_no', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount', 'is_fee', 'is_topping'])

    # 5. Purchases
    df_p_head = table(raw, 'DonNhapHang.xlsx::Sheet1', 0)
    df_p_det = table(raw, 'DonNhapHang_ChiTiet.xlsx::Sheet1', 0)
    
    purchases_list = []
    if df_p_head is not None and not df_p_head.empty and df_p_det is not None and not df_p_det.empty:
        df_p_head['Mã đơn nhập'] = df_p_head['Mã đơn nhập'].astype(str).str.strip()
        df_p_det['Mã đơn nhập'] = df_p_det['Mã đơn nhập'].astype(str).str.strip()
        merged_p = pd.merge(df_p_det, df_p_head, on='Mã đơn nhập', how='left')
        
        for _, row in merged_p.iterrows():
            r_id = str(row.get('Mã đơn nhập', '')).strip()
            r_date = parse_date(row.get('Ngày nhập'))
            supplier = str(row.get('Mã nhà cung cấp', '')).strip()
            sku = str(row.get('Mã SKU', '')).strip()
            lot_id = str(row.get('Mã lô', '')).strip()
            expiry = parse_date(row.get('Hạn sử dụng'))
            qty = parse_number(row.get('Số lượng nhập', 0))
            
            p_name = None
            p_match = products[products['product_code'] == sku]
            if not p_match.empty:
                p_name = p_match.iloc[0]['product_name']

            purchases_list.append({
                'receipt_id': r_id,
                'receipt_date': r_date,
                'supplier': supplier,
                'product_code': sku if sku and sku != 'nan' else None,
                'product_name': p_name,
                'unit': 'viên',
                'qty': qty if qty else 0.0,
                'factor': 1.0,
                'qty_base': qty if qty else 0.0,
                'cancelled': False,
                'lot_id': lot_id if lot_id and lot_id != 'nan' else None,
                'expiry': expiry
            })

    purchases = pd.DataFrame(purchases_list)
    if purchases.empty:
        purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'cancelled', 'lot_id', 'expiry'])

    # Other required placeholder tables
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    stock = pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])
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
        'customers': pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date']),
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
