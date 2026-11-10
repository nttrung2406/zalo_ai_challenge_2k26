import pandas as pd
import numpy as np
import re

NOTES = """
biz_121 Data Notes (Pharmacy / Drugstore):
1. Data Sources:
   - DonHang_ChiTiet.xlsx::Sheet1: Sales order lines (82,920 rows). Contains order header fields (Mã đơn hàng, Ngày đặt hàng, Trạng thái đơn hàng, Tên khách hàng) which are sparse on continuation rows and need forward-filling of order keys and grouping for order-level attributes.
   - DuLieuXuat.xlsx::DanhSachQuyDoi: Unit conversion table (83 rows) specifying conversion rates between big units (hộp, vỉ, chai, tuýp, lốc) and base units (viên, gói, ống, etc.).
   - DuLieuXuat.xlsx::DanhSachSanPham: Product catalog (80 rows) containing SKU, product name, base unit, product group (Loại sản phẩm).
   - DuLieuXuat.xlsx::DonNhapHang: Purchase order headers (566 rows) with receipt ID, date, supplier ID.
   - DuLieuXuat.xlsx::DonNhapHang_ChiTiet: Purchase order detail lines (3,665 rows) with SKU, batch ID (Mã lô), expiry date, and quantity.
   - DuLieuXuat.xlsx::DonHang_Lo: Order batch allocation (84,745 rows) mapping order ID to batch ID, quantity sold, and quantity returned.
   - DuLieuXuat.xlsx::DanhSachThuoc: Drug attributes (80 rows) indicating active ingredients and whether it is a prescription drug (Thuốc kê đơn).

2. Data Processing & Standardization:
   - Order Status Mapping: 'Đã hoàn thành' -> 'hoàn thành', 'Đã hủy' -> 'huỷ', 'Đã hoàn hàng' -> 'trả hàng', 'Đang giao dịch' -> 'đang giao'.
   - Customer Handling: Walk-in customers ('kl', 'khách lẻ', blank) have customer_id = None.
   - Units & Quantities: Factor and base quantities are computed using the conversion table (`DanhSachQuyDoi`).
   - Purchases & Lots: Linked via receipts and batches. Lot tracking is available via `lot_sales` and `lots`.
   - Data Range: Spans from 2025-03-01 to 2026-09-20.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    # -------------------------------------------------------------
    # 1. Load Products & Catalog
    # -------------------------------------------------------------
    df_prod = table(raw, 'DuLieuXuat.xlsx::DanhSachSanPham', header_row=0)
    # Expected columns: Mã SKU, Tên sản phẩm, Đơn vị, Loại sản phẩm
    products_list = []
    for _, row in df_prod.iterrows():
        sku = str(row.get('Mã SKU', '')).strip()
        name = str(row.get('Tên sản phẩm', '')).strip()
        base_unit = str(row.get('Đơn vị', '')).strip()
        group = str(row.get('Loại sản phẩm', '')).strip()
        if not sku or sku == 'nan':
            continue
        products_list.append({
            'product_code': sku,
            'product_name': name,
            'group': group,
            'base_unit': base_unit,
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

    # Load Drug Info (DanhSachThuoc)
    df_thuoc = table(raw, 'DuLieuXuat.xlsx::DanhSachThuoc', header_row=0)
    # Expected columns: Mã SKU, Hoạt chất, Thuốc kê đơn
    thuoc_map = {}
    for _, row in df_thuoc.iterrows():
        sku = str(row.get('Mã SKU', '')).strip()
        active_ing = row.get('Hoạt chất')
        active_ing = str(active_ing).strip() if pd.notnull(active_ing) and str(active_ing).strip() != 'nan' else None
        is_rx_val = row.get('Thuốc kê đơn', False)
        if isinstance(is_rx_val, str):
            is_rx = is_rx_val.strip().lower() in ('true', '1', 'yes')
        else:
            is_rx = bool(is_rx_val)
        thuoc_map[sku] = {'active_ingredient': active_ing, 'is_rx': is_rx}

    if not products.empty:
        products['active_ingredient'] = products['product_code'].map(lambda x: thuoc_map.get(x, {}).get('active_ingredient'))
        products['is_rx'] = products['product_code'].map(lambda x: thuoc_map.get(x, {}).get('is_rx', False))

    # Map name to product_code for lookup
    name_to_code = dict(zip(products['product_name'], products['product_code']))
    code_to_name = dict(zip(products['product_code'], products['product_name']))

    # -------------------------------------------------------------
    # 2. Load Unit Conversions (DanhSachQuyDoi)
    # -------------------------------------------------------------
    df_conv = table(raw, 'DuLieuXuat.xlsx::DanhSachQuyDoi', header_row=0)
    # Columns: Tên sản phẩm, Đơn vị quy đổi, Tỉ lệ quy đổi, Đơn vị cơ bản
    units_list = []
    conversion_dict = {}  # (product_name, unit) -> factor
    for _, row in df_conv.iterrows():
        pname = str(row.get('Tên sản phẩm', '')).strip()
        unit = str(row.get('Đơn vị quy đổi', '')).strip()
        factor = parse_number(row.get('Tỉ lệ quy đổi'))
        base_u = str(row.get('Đơn vị cơ bản', '')).strip()
        if pname and unit and pd.notnull(factor):
            conversion_dict[(pname, unit)] = float(factor)
            units_list.append({
                'product_code': name_to_code.get(pname),
                'product_name': pname,
                'unit': unit,
                'factor': float(factor),
                'price': np.nan
            })
    units = pd.DataFrame(units_list)
    if units.empty:
        units = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor', 'price'])

    # Also add base units with factor 1.0 for all products
    for _, p in products.iterrows():
        base_u = p['base_unit']
        pname = p['product_name']
        if pname and base_u:
            conversion_dict[(pname, base_u)] = 1.0

    # -------------------------------------------------------------
    # 3. Load Sales Orders & Lines (DonHang_ChiTiet.xlsx)
    # -------------------------------------------------------------
    df_sales = table(raw, 'DonHang_ChiTiet.xlsx::Sheet1', header_row=2)
    # Columns expected: Mã đơn hàng, Ngày đặt hàng, Trạng thái đơn hàng, Tên khách hàng, Tên sản phẩm, Số lượng sản phẩm, Giá sản phẩm, Tổng tiền, Đơn vị tính
    
    # Forward fill order keys on continuation rows
    df_sales['__order_id_raw'] = df_sales['Mã đơn hàng'].astype(str).str.strip()
    df_sales['__order_id_raw'] = df_sales['__order_id_raw'].replace({'nan': None, '': None})
    df_sales['__order_id_filled'] = df_sales['__order_id_raw'].ffill()

    # If some rows have no order id even after ffill (e.g. at the very top), assign unique order ids
    unassigned_mask = df_sales['__order_id_filled'].isna() | (df_sales['__order_id_filled'] == 'None')
    if unassigned_mask.any():
        df_sales.loc[unassigned_mask, '__order_id_filled'] = [f'AUTO_{i}' for i in range(unassigned_mask.sum())]

    # Clean and parse order-level fields per order group
    def parse_status(val):
        if pd.isna(val):
            return 'hoàn thành'
        s = str(val).strip().lower()
        if 'hủy' in s or 'huỷ' in s:
            return 'huỷ'
        elif 'hoàn hàng' in s or 'trả hàng' in s:
            return 'trả hàng'
        elif 'đang giao' in s:
            return 'đang giao'
        else:
            return 'hoàn thành'

    # Transform order-level fields using first row of each order group
    df_sales['order_date'] = date_series(df_sales['Ngày đặt hàng'])
    df_sales['status_mapped'] = df_sales['Trạng thái đơn hàng'].map(parse_status)
    df_sales['customer_name_clean'] = df_sales['Tên khách hàng'].astype(str).str.strip()
    df_sales['customer_name_clean'] = df_sales['customer_name_clean'].replace({'nan': None, '': None, 'kl': None, 'khách lẻ': None})

    # Groupby transform to propagate order-level attributes to continuation rows
    df_sales['order_id'] = df_sales['__order_id_filled']
    df_sales['order_date'] = df_sales.groupby('order_id')['order_date'].transform('first')
    df_sales['status'] = df_sales.groupby('order_id')['status_mapped'].transform('first').fillna('hoàn thành')
    df_sales['customer_name'] = df_sales.groupby('order_id')['customer_name_clean'].transform('first')

    # Build orders table
    orders_list = []
    lines_list = []

    grouped = df_sales.groupby('order_id', sort=False)
    for oid, group in grouped:
        odate = group['order_date'].iloc[0]
        if pd.isna(odate):
            odate = pd.Timestamp('2025-01-01')
        ostatus = group['status'].iloc[0]
        cname = group['customer_name'].iloc[0]

        line_amounts = money_series(group['Tổng tiền'])
        goods_total = float(line_amounts.sum()) if not line_amounts.isna().all() else 0.0

        orders_list.append({
            'order_id': str(oid),
            'order_date': pd.to_datetime(odate).normalize(),
            'status': ostatus,
            'customer_id': None,
            'customer_name': cname,
            'payment_method': 'tiền mặt',
            'payment_raw': 'tiền mặt',
            'goods_total': goods_total,
            'total_payable': goods_total,
            'paid_at_purchase': goods_total if ostatus == 'hoàn thành' else 0.0
        })

        for idx, row in group.iterrows():
            pname = str(row.get('Tên sản phẩm', '')).strip()
            qty = parse_number(row.get('Số lượng sản phẩm', 1))
            if pd.isna(qty):
                qty = 1.0
            unit_price = parse_money(row.get('Giá sản phẩm', 0))
            amount = parse_money(row.get('Tổng tiền', 0))
            if pd.isna(amount):
                amount = qty * (unit_price if not pd.isna(unit_price) else 0.0)
            unit = str(row.get('Đơn vị tính', '')).strip()

            pcode = name_to_code.get(pname)
            factor = conversion_dict.get((pname, unit), 1.0)
            qty_base = qty * factor

            lines_list.append({
                'order_id': str(oid),
                'line_no': float(len(lines_list) + 1),
                'product_code': pcode,
                'product_name': pname,
                'unit': unit,
                'qty': float(qty),
                'factor': float(factor),
                'qty_base': float(qty_base),
                'unit_price': float(unit_price) if not pd.isna(unit_price) else np.nan,
                'line_discount': 0.0,
                'amount': float(amount) if not pd.isna(amount) else 0.0,
                'is_fee': False,
                'is_topping': False,
                'imei': None
            })

    orders = pd.DataFrame(orders_list)
    lines = pd.DataFrame(lines_list)

    if orders.empty:
        orders = pd.DataFrame(columns=['order_id', 'order_date', 'status', 'payment_method', 'total_payable', 'paid_at_purchase'])
    if lines.empty:
        lines = pd.DataFrame(columns=['order_id', 'line_no', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'amount'])

    # -------------------------------------------------------------
    # 4. Load Purchases (DonNhapHang & DonNhapHang_ChiTiet)
    # -------------------------------------------------------------
    df_nh_head = table(raw, 'DuLieuXuat.xlsx::DonNhapHang', header_row=0)
    df_nh_det = table(raw, 'DuLieuXuat.xlsx::DonNhapHang_ChiTiet', header_row=0)

    purchases_list = []
    if not df_nh_head.empty and not df_nh_det.empty:
        head_dict = {}
        for _, row in df_nh_head.iterrows():
            pid = str(row.get('Mã đơn nhập', '')).strip()
            pdate = parse_date(row.get('Ngày nhập'))
            supplier = str(row.get('Mã nhà cung cấp', '')).strip()
            head_dict[pid] = {'date': pdate, 'supplier': supplier}

        for _, row in df_nh_det.iterrows():
            pid = str(row.get('Mã đơn nhập', '')).strip()
            sku = str(row.get('Mã SKU', '')).strip()
            lot_id = str(row.get('Mã lô', '')).strip()
            expiry = parse_date(row.get('Hạn sử dụng'))
            qty_in = parse_number(row.get('Số lượng nhập', 0))

            meta = head_dict.get(pid, {})
            pdate = meta.get('date')
            supplier = meta.get('supplier')
            pname = code_to_name.get(sku, sku)

            purchases_list.append({
                'receipt_id': pid,
                'receipt_date': pdate if pd.notnull(pdate) else pd.Timestamp('2025-01-01'),
                'supplier': supplier,
                'product_code': sku,
                'product_name': pname,
                'unit': 'viên', # Base unit typically
                'qty': float(qty_in) if pd.notnull(qty_in) else 0.0,
                'factor': 1.0,
                'qty_base': float(qty_in) if pd.notnull(qty_in) else 0.0,
                'unit_cost': np.nan,
                'amount': np.nan,
                'cancelled': False,
                'lot_id': lot_id,
                'expiry': expiry
            })

    purchases = pd.DataFrame(purchases_list)
    if purchases.empty:
        purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'qty', 'qty_base', 'lot_id', 'expiry'])

    # -------------------------------------------------------------
    # 5. Load Lots & Lot Sales (DonHang_Lo)
    # -------------------------------------------------------------
    df_lot = table(raw, 'DuLieuXuat.xlsx::DonHang_Lo', header_row=0)
    lot_sales_list = []
    if not df_lot.empty:
        for _, row in df_lot.iterrows():
            oid = str(row.get('Mã đơn hàng', '')).strip()
            lot_id = str(row.get('Mã lô', '')).strip()
            qty_sold = parse_number(row.get('Số lượng', 0))
            qty_ret = parse_number(row.get('Số lượng trả', 0))
            lot_sales_list.append({
                'order_id': oid,
                'line_no': 1.0,
                'lot_id': lot_id,
                'qty_base': float(qty_sold) if pd.notnull(qty_sold) else 0.0,
                'qty_base_returned': float(qty_ret) if pd.notnull(qty_ret) else 0.0
            })
    lot_sales = pd.DataFrame(lot_sales_list)
    if lot_sales.empty:
        lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])

    # -------------------------------------------------------------
    # 6. Additional Standard Empty/Placeholder Tables
    # -------------------------------------------------------------
    customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date', 'group'])
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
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
