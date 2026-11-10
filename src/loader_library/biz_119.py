import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
Business biz_119 is a pharmacy retail shop.
Data coverage spans from 01/01/2025 to 13/07/2026.

Tables produced:
1. orders: One row per sales order/invoice, aggregated from DanhSachHoaDon (monthly sheets) and enriched with order-level fields.
2. lines: One row per sale line item from DanhSachHoaDonChiTiet, with duplicates dropped and quantities mapped to base units.
3. products: Item catalog from DanhSachSanPham, enriched with active ingredients and prescription status from DanhSachThuoc.
4. units: Unit conversions derived from README specs for products.
5. customers: Customer records from DanhSachKhachHang.
6. payments: Payment records derived or structured.
7. purchases: Goods receipts from DanhSachNhapHang and DanhSachChiTietNhapHang.
8. stock: Inventory snapshot from BaoCaoTonKho.
9. lots: Lot/batch inventory records from DanhSachLoHang.
10. lot_sales: Sales allocation per lot from DanhSachHoaDonChiTietLo.
11. suppliers: Supplier catalog derived from purchases.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # ---------------------------------------------------------
    # 1. Products Catalog & Units
    # ---------------------------------------------------------
    prod_df = raw.get('DanhSachSanPham.xlsx::Sheet1', pd.DataFrame())
    thuoc_df = raw.get('DanhSachThuoc.xlsx::Sheet1', pd.DataFrame())
    
    if not prod_df.empty:
        p_data = prod_df[~prod_df.iloc[:, 1].astype(str).str.lower().str.contains('mã hàng', na=False)].copy()
        products = pd.DataFrame()
        products['product_code'] = p_data.iloc[:, 1].astype(str)
        products['product_name'] = p_data.iloc[:, 3].astype(str)
        products['group'] = p_data.iloc[:, 9].astype(str)
        products['base_unit'] = p_data.iloc[:, 15].astype(str)
        products['price'] = number_series(p_data.iloc[:, 14])
        products['is_goods'] = True
        products['active'] = True
        
        if not thuoc_df.empty:
            t_data = thuoc_df[~thuoc_df.iloc[:, 0].astype(str).str.lower().str.contains('mã hàng', na=False)].copy()
            t_sub = t_data.iloc[:, [0, 1, 2]].copy()
            t_sub.columns = ['product_code', 'active_ingredient', 'is_rx']
            t_sub['is_rx'] = t_sub['is_rx'].astype(str).str.lower().isin(['true', '1', 'yes'])
            products = products.merge(t_sub, on='product_code', how='left')
        else:
            products['is_rx'] = False
            products['active_ingredient'] = None
            
        products['brand'] = None
        products['size_label'] = None
        products['aliases'] = [[] for _ in range(len(products))]
        products['cost_base'] = np.nan
    else:
        products = pd.DataFrame(columns=['product_code', 'product_name', 'group', 'base_unit', 'cost_base', 'price', 'aliases', 'is_rx', 'active_ingredient', 'brand', 'size_label', 'is_goods', 'active'])

    conversion_rules = {
        'Panadol Extra hộp 15 vỉ x 12 viên': [('hộp', 180), ('vỉ', 12), ('viên', 1)],
        'Hapacol 250 hộp 24 gói': [('hộp', 24), ('gói', 1)],
        'Panadol 500mg hộp 10 vỉ x 12 viên': [('hộp', 120), ('vỉ', 12), ('viên', 1)],
        'Tiffy Dey hộp 25 vỉ x 4 viên': [('hộp', 100), ('vỉ', 4), ('viên', 1)],
        'Nước muối sinh lý Natri clorid 0,9% Vĩnh Phúc chai 500ml': [('chai', 1)],
        'Berberin 100mg Mekophar chai 100 viên': [('chai', 100), ('viên', 1)],
        'Amoxicillin 500mg Domesco hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Efferalgan 500mg viên sủi hộp 4 vỉ x 4 viên': [('hộp', 16), ('vỉ', 4), ('viên', 1)],
        'Clarityne 10mg hộp 1 vỉ x 10 viên': [('hộp', 10), ('vỉ', 1), ('viên', 1)],
        'Decolgen Forte hộp 30 vỉ x 4 viên': [('hộp', 120), ('vỉ', 4), ('viên', 1)],
        'Oresol 245 DHG hộp 20 gói': [('hộp', 20), ('gói', 1)],
        'Smecta hộp 30 gói': [('hộp', 30), ('gói', 1)],
        'Phosphalugel hộp 26 gói': [('hộp', 26), ('gói', 1)],
        'Strepsils Cool hộp 2 vỉ x 12 viên': [('hộp', 24), ('vỉ', 12), ('viên', 1)],
        'Clorpheniramin 4mg DHG hộp 10 vỉ x 20 viên': [('hộp', 200), ('vỉ', 20), ('viên', 1)],
        'Yumangel hộp 20 gói': [('hộp', 20), ('gói', 1)],
        'Cefuroxim 500mg Vidipha hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Băng cá nhân Urgo Transparent hộp 100 miếng': [('hộp', 100), ('miếng', 1)],
        'Hapacol 150 hộp 24 gói': [('hộp', 24), ('gói', 1)],
        'Eugica hộp 10 vỉ x 10 viên nang': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'UPSA-C 1g viên sủi tuýp 10 viên': [('tuýp', 10), ('viên', 1)],
        'Lorastad 10mg Stella hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Cetirizin 10mg Domesco hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Amlodipin 5mg Domesco hộp 3 vỉ x 10 viên': [('hộp', 30), ('vỉ', 10), ('viên', 1)],
        'Panadol Cảm Cúm hộp 15 vỉ x 12 viên': [('hộp', 180), ('vỉ', 12), ('viên', 1)],
        'Alaxan hộp 25 vỉ x 4 viên': [('hộp', 100), ('vỉ', 4), ('viên', 1)],
        'Gofen 400 hộp 5 vỉ x 10 viên nang': [('hộp', 50), ('vỉ', 10), ('viên', 1)],
        'Acemuc Kids 200mg hộp 30 gói': [('hộp', 30), ('gói', 1)],
        'Gaviscon hộp 24 gói x 10ml': [('hộp', 24), ('gói', 1)],
        'Enterogermina 2 tỷ/5ml hộp 20 ống': [('hộp', 20), ('ống', 1)],
        'Omeprazol 20mg DHG hộp 3 vỉ x 10 viên': [('hộp', 30), ('vỉ', 10), ('viên', 1)],
        'Vitamin C 500mg Quapharco hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Efticol 0,9% lốc 10 lọ x 10ml': [('lốc', 10), ('lọ', 1)],
        'Magne-B6 Corbière hộp 5 vỉ x 10 viên': [('hộp', 50), ('vỉ', 10), ('viên', 1)],
        'Loperamid 2mg Domesco hộp 5 vỉ x 10 viên': [('hộp', 50), ('vỉ', 10), ('viên', 1)],
        'Metformin Stella 500mg hộp 6 vỉ x 10 viên': [('hộp', 60), ('vỉ', 10), ('viên', 1)],
        'Zyrtec 10mg hộp 1 vỉ x 10 viên': [('hộp', 10), ('vỉ', 1), ('viên', 1)],
        'Telfast HD 180mg hộp 3 vỉ x 10 viên': [('hộp', 30), ('vỉ', 10), ('viên', 1)],
        'Hagifen 400mg DHG hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Enervon hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Savi Losartan 50mg hộp 3 vỉ x 10 viên': [('hộp', 30), ('vỉ', 10), ('viên', 1)],
        'Air-X 80mg viên nhai hộp 10 vỉ x 10 viên': [('hộp', 100), ('vỉ', 10), ('viên', 1)],
        'Biosubtyl-II hộp 25 gói': [('hộp', 25), ('gói', 1)],
        'Berocca Performance viên sủi tuýp 10 viên': [('tuýp', 10), ('viên', 1)],
        'Prednisolon 5mg Boston chai 500 viên': [('chai', 500), ('viên', 1)],
        'Bio-acimin Gold men vi sinh hộp 30 gói': [('hộp', 30), ('gói', 1)],
        'Boganic Traphaco hộp 5 vỉ x 20 viên': [('hộp', 100), ('vỉ', 20), ('viên', 1)],
        'Calcium Corbière Extra 10ml hộp 30 ống': [('hộp', 30), ('ống', 1)],
        'Bisolvon 8mg hộp 3 vỉ x 10 viên': [('hộp', 30), ('vỉ', 10), ('viên', 1)],
        'Khánh An': [('hộp', 50), ('cái', 1)]
    }

    units_rows = []
    for _, row in products.iterrows():
        pname = row['product_name']
        pcode = row['product_code']
        bunit = row['base_unit']
        matched_rules = None
        for k, v in conversion_rules.items():
            if norm_key(k) in norm_key(str(pname)) or norm_key(str(pname)) in norm_key(k):
                matched_rules = v
                break
        if matched_rules:
            for u, f in matched_rules:
                units_rows.append({'product_code': pcode, 'product_name': pname, 'unit': u, 'factor': float(f), 'price': np.nan})
        else:
            units_rows.append({'product_code': pcode, 'product_name': pname, 'unit': bunit, 'factor': 1.0, 'price': row['price']})
    
    units = pd.DataFrame(units_rows).drop_duplicates(subset=['product_code', 'unit'])

    # ---------------------------------------------------------
    # 2. Customers
    # ---------------------------------------------------------
    cust_df = raw.get('DanhSachKhachHang.xlsx::Sheet1', pd.DataFrame())
    if not cust_df.empty:
        c_data = cust_df[~cust_df.iloc[:, 2].astype(str).str.lower().str.contains('mã khách', na=False)].copy()
        customers = pd.DataFrame()
        customers['customer_id'] = c_data.iloc[:, 2].astype(str)
        customers['customer_name'] = c_data.iloc[:, 5].astype(str)
        customers['phone'] = c_data.iloc[:, 9].astype(str).str.replace(r'\.0$', '', regex=True)
        customers['phone'] = customers['phone'].apply(lambda x: None if x in ['nan', 'None'] else x)
        customers['gender'] = None
        customers['address'] = c_data.iloc[:, 11].astype(str) if c_data.shape[1] > 11 else None
        customers['register_date'] = pd.NaT
    else:
        customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date'])

    # ---------------------------------------------------------
    # 3. Orders & Lines
    # ---------------------------------------------------------
    order_keys = [k for k in raw.keys() if 'DanhSachHoaDon.xlsx' in k]
    order_list = []
    for k in order_keys:
        df = raw[k]
        if df.empty: continue
        yr = sheet_year(k)
        df_clean = df[~df.iloc[:, 0].astype(str).str.lower().str.contains('tổng|cộng|stt|mã hóa đơn', na=False)]
        
        tmp = pd.DataFrame()
        tmp['order_id'] = df_clean.iloc[:, 0].astype(str)
        tmp['order_date'] = date_series(df_clean.iloc[:, 1], default_year=yr)
        tmp['customer_id'] = df_clean.iloc[:, 2].apply(lambda x: None if pd.isna(x) or str(x).lower() in ['nan', 'none', '', 'mã kh'] else str(x))
        tmp['customer_name'] = df_clean.iloc[:, 3].fillna('Khách lẻ')
        tmp['goods_total'] = money_series(df_clean.iloc[:, 4])
        tmp['order_discount'] = money_series(df_clean.iloc[:, 5])
        tmp['paid_at_purchase'] = money_series(df_clean.iloc[:, 6])
        
        status_raw = df_clean.iloc[:, 7].astype(str).str.strip()
        status_map = {
            'Hoàn thành': 'hoàn thành',
            'Đã hủy': 'huỷ',
            'Đã trả hàng': 'trả hàng',
            'Đang giao hàng': 'đang giao'
        }
        tmp['status'] = status_raw.map(status_map).fillna('hoàn thành')
        tmp['order_time'] = pd.to_datetime(df_clean.iloc[:, 8], errors='coerce')
        tmp['total_payable'] = money_series(df_clean.iloc[:, 9])
        
        if df_clean.shape[1] > 10:
            tmp['note'] = df_clean.iloc[:, 10].astype(str)
            tmp['note'] = tmp['note'].apply(lambda x: None if x in ['nan', 'None', '0', '0.0', 'còn nợ'] else x)
        else:
            tmp['note'] = None
            
        order_list.append(tmp)
        
    orders = pd.concat(order_list, ignore_index=True) if order_list else pd.DataFrame()
    if not orders.empty:
        orders = orders.drop_duplicates(subset=['order_id']).reset_index(drop=True)

    # Lines with mapping product names to canonical catalog
    line_df = raw.get('DanhSachHoaDonChiTiet.xlsx::Sheet1', pd.DataFrame())
    if not line_df.empty:
        l_data = line_df[~line_df.iloc[:, 0].astype(str).str.lower().str.contains('mã hóa đơn', na=False)].copy()
        lines = pd.DataFrame()
        lines['order_id'] = l_data.iloc[:, 0].astype(str)
        lines['product_code'] = l_data.iloc[:, 1].astype(str)
        lines['product_name'] = l_data.iloc[:, 2].astype(str)
        lines['qty'] = number_series(l_data.iloc[:, 3])
        lines['unit_price'] = money_series(l_data.iloc[:, 4])
        lines['line_discount'] = money_series(l_data.iloc[:, 5])
        lines['amount'] = money_series(l_data.iloc[:, 6])
        lines['qty_base'] = number_series(l_data.iloc[:, 7])
        lines['line_no'] = number_series(l_data.iloc[:, 8])
        lines['unit'] = None
        lines['factor'] = lines['qty_base'] / lines['qty'].replace(0, np.nan)
        lines['factor'] = lines['factor'].fillna(1.0)
        lines['is_fee'] = False
        lines['is_topping'] = False
        lines['imei'] = None
        
        # Standardize product_name using the products catalog mapping
        code_to_name = dict(zip(products['product_code'], products['product_name']))
        lines['product_name'] = lines['product_code'].map(code_to_name).fillna(lines['product_name'])
        
        lines = lines.drop_duplicates(subset=['order_id', 'product_code', 'qty', 'unit_price', 'amount']).reset_index(drop=True)
    else:
        lines = pd.DataFrame(columns=['order_id', 'line_no', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount', 'is_fee', 'is_topping', 'imei'])

    # ---------------------------------------------------------
    # 4. Purchases & Stock & Lots
    # ---------------------------------------------------------
    p_head = raw.get('DanhSachNhapHang.xlsx::Sheet1', pd.DataFrame())
    p_det = raw.get('DanhSachChiTietNhapHang.xlsx::Sheet1', pd.DataFrame())
    
    if not p_det.empty and not p_head.empty:
        ph_data = p_head[~p_head.iloc[:, 0].astype(str).str.lower().str.contains('mã nhập', na=False)].copy()
        pd_data = p_det[~p_det.iloc[:, 0].astype(str).str.lower().str.contains('mã nhập', na=False)].copy()
        
        p_head_clean = pd.DataFrame()
        p_head_clean['receipt_id'] = ph_data.iloc[:, 0].astype(str)
        p_head_clean['receipt_date'] = date_series(ph_data.iloc[:, 1])
        p_head_clean['supplier'] = ph_data.iloc[:, 2].astype(str)
        
        p_det_clean = pd.DataFrame()
        p_det_clean['receipt_id'] = pd_data.iloc[:, 0].astype(str)
        p_det_clean['line_no'] = number_series(pd_data.iloc[:, 1])
        p_det_clean['product_code'] = pd_data.iloc[:, 2].astype(str)
        p_det_clean['unit'] = pd_data.iloc[:, 3].astype(str)
        p_det_clean['qty'] = number_series(pd_data.iloc[:, 4])
        p_det_clean['unit_cost'] = money_series(pd_data.iloc[:, 5])
        p_det_clean['lot_id'] = pd_data.iloc[:, 6].astype(str)
        p_det_clean['expiry'] = date_series(pd_data.iloc[:, 7])
        
        purchases = p_det_clean.merge(p_head_clean, on='receipt_id', how='left')
        purchases['amount'] = purchases['qty'] * purchases['unit_cost']
        purchases['cancelled'] = False
        purchases['note'] = None
        
        purchases['factor'] = 1.0
        for idx, row in purchases.iterrows():
            pcode = row['product_code']
            u = row['unit']
            match_u = units[(units['product_code'] == pcode) & (units['unit'] == u)]
            if not match_u.empty:
                purchases.at[idx, 'factor'] = match_u.iloc[0]['factor']
        purchases['qty_base'] = purchases['qty'] * purchases['factor']
        
        purchases = purchases.merge(products[['product_code', 'product_name']], on='product_code', how='left', suffixes=('', '_prod'))
        if 'product_name_prod' in purchases.columns:
            purchases['product_name'] = purchases['product_name_prod']
            purchases = purchases.drop(columns=['product_name_prod'])
            
        purchases = purchases[['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note', 'lot_id', 'expiry']]
    else:
        purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note', 'lot_id', 'expiry'])

    # Stock
    stock_df = raw.get('BaoCaoTonKho.xlsx::Sheet1', pd.DataFrame())
    if not stock_df.empty:
        s_data = stock_df[~stock_df.iloc[:, 0].astype(str).str.lower().str.contains('mã hàng', na=False)].copy()
        stock = pd.DataFrame()
        stock['product_code'] = s_data.iloc[:, 0].astype(str)
        stock['product_name'] = s_data.iloc[:, 1].astype(str)
        stock['unit'] = s_data.iloc[:, 2].astype(str)
        stock['qty_base'] = number_series(s_data.iloc[:, 3])
        stock['as_of'] = pd.to_datetime('2026-07-13')
    else:
        stock = pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit'])

    # Lots
    lots_df = raw.get('DanhSachLoHang.xlsx::Sheet1', pd.DataFrame())
    if not lots_df.empty:
        l_data = lots_df[~lots_df.iloc[:, 0].astype(str).str.lower().str.contains('mã nhập', na=False)].copy()
        lots = pd.DataFrame()
        lots['receipt_id'] = l_data.iloc[:, 0].astype(str)
        lots['product_code'] = l_data.iloc[:, 1].astype(str)
        lots['lot_id'] = l_data.iloc[:, 2].astype(str)
        lots['expiry'] = date_series(l_data.iloc[:, 3])
        lots['qty_base_in'] = number_series(l_data.iloc[:, 4])
        lots = lots.merge(products[['product_code', 'product_name']], on='product_code', how='left')
        lots = lots.merge(purchases[['receipt_id', 'receipt_date', 'unit_cost']].drop_duplicates(subset=['receipt_id']), on='receipt_id', how='left')
        lots['unit_cost_base'] = lots['unit_cost']
    else:
        lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])

    # Lot Sales
    ls_df = raw.get('DanhSachHoaDonChiTietLo.xlsx::Sheet1', pd.DataFrame())
    if not ls_df.empty:
        ls_data = ls_df[~ls_df.iloc[:, 0].astype(str).str.lower().str.contains('mã hóa đơn', na=False)].copy()
        lot_sales = pd.DataFrame()
        lot_sales['order_id'] = ls_data.iloc[:, 0].astype(str)
        lot_sales['line_no'] = number_series(ls_data.iloc[:, 1])
        lot_sales['lot_id'] = ls_data.iloc[:, 2].astype(str)
        lot_sales['qty_base'] = number_series(ls_data.iloc[:, 3])
        lot_sales['qty_base_returned'] = number_series(ls_data.iloc[:, 4])
    else:
        lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])

    # ---------------------------------------------------------
    # 5. Payments & Suppliers & Others
    # ---------------------------------------------------------
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    
    suppliers_list = []
    if not purchases.empty and 'supplier' in purchases.columns:
        sups = purchases['supplier'].dropna().unique()
        sups = [s for s in sups if s.lower() not in ['mã ncc', 'nan']]
        suppliers_list = [{'supplier_id': s, 'supplier_name': s} for s in sups]
    suppliers = pd.DataFrame(suppliers_list) if suppliers_list else pd.DataFrame(columns=['supplier_id', 'supplier_name'])

    staff = pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date'])
    expenses = pd.DataFrame(columns=['date', 'category', 'amount', 'note'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    price_history = pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit'])
    deliveries = pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver'])
    debt_terms = pd.DataFrame(columns=['order_id', 'days', 'due_date'])
    debts = pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount', 'paid_date'])
    installments = pd.DataFrame(columns=['order_id', 'customer_id', 'due_date', 'amount_due', 'paid_amount', 'paid_date'])
    warranty = pd.DataFrame(columns=['date', 'order_id', 'imei', 'product_name', 'customer_name'])
    cash_shifts = pd.DataFrame(columns=['date', 'shift', 'cash_amount'])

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
