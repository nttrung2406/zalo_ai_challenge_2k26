import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
Business biz_128 (Restaurant / F&B Shop) Data Notes:
- Data Date Range: April 01, 2025 to September 07, 2026.
- Covered Tables:
  1. orders: Sales invoices extracted from monthly sheets in 'DanhSachHoaDon.xlsx' combined with table details from 'DanhSachHoaDonPhongBan.xlsx'.
     - Status mappings: 'xong', 'Thành công' -> 'hoàn thành'; 'hủy', 'Huỷ đơn' -> 'huỷ'; 'hàng trả về', 'Đổi trả' -> 'trả hàng'; 'Đang giao hàng' -> 'đang giao'.
  2. lines: Order items from 'DanhSachHoaDonChiTiet.xlsx'. Export duplicates are dropped.
  3. products: Master product catalog from 'DanhSachSanPham.xlsx'.
  4. stock: Inventory snapshot from 'BaoCaoTonKho.xlsx'.
  5. purchases & purchases_lines: Goods receipts from 'DanhSachNhapHang.xlsx' and 'DanhSachChiTietNhapHang.xlsx'.
  6. customers: Customer master list from 'DanhSachKhachHang.xlsx'.
- Unit Conversions (based on README):
  - Bia Tiger lon: 1 thùng = 24 lon
  - Bia Sài Gòn Special lon: 1 thùng = 24 lon
  - Coca-Cola lon: 1 thùng = 24 lon
  - Bia Tiger Bạc lon: 1 thùng = 24 lon
  - Nước suối: 1 thùng = 24 chai
  - Bia Heineken lon: 1 thùng = 24 lon
  - Bia Sài Gòn Lager chai: 1 két = 20 chai
  - 7Up lon: 1 thùng = 24 lon
- Limitations & Missing Data:
  - No separate payments table is provided; payment tracking is maintained via order-level fields.
  - Cost prices are not recorded in sales lines or catalog (margin calculations depend on purchases/stock where available).
- Special rules: Room/Table ('Phòng/Bàn'), area ('Khu vực'), and guest count ('Số khách') are loaded into orders and linked from 'DanhSachHoaDonPhongBan.xlsx'.
"""

def load(raw: dict) -> dict[str, pd.DataFrame]:
    # 1. Products Catalog
    prod_raw = table(raw, 'DanhSachSanPham.xlsx::Sheet1', 0)
    products = pd.DataFrame()
    if not prod_raw.empty:
        products['product_code'] = prod_raw.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
        products['product_name'] = prod_raw.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip()
        products['group'] = prod_raw.get('Nhóm hàng(3 Cấp)', pd.Series(dtype=str)).astype(str).str.strip()
        products['base_unit'] = prod_raw.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip()
        products['price'] = number_series(prod_raw.get('Giá bán', pd.Series(dtype=float)))
        products['active'] = True
        products['is_goods'] = True
        products['aliases'] = [[] for _ in range(len(products))]

    # Unit Conversion factors mapping based on README & profile
    unit_factors = {
        'thùng': 24,
        'két': 20,
        'lon': 1,
        'chai': 1,
        'đĩa': 1,
        'nồi': 1,
        'phần': 1,
        'ly': 1,
        'con': 1,
        'tô': 1,
        'lần': 1
    }

    # 2. Customers
    cust_raw = table(raw, 'DanhSachKhachHang.xlsx::Sheet1', 0)
    customers = pd.DataFrame()
    if not cust_raw.empty:
        customers['customer_id'] = cust_raw.get('Mã khách hàng', pd.Series(dtype=str)).astype(str).str.strip()
        customers['customer_name'] = cust_raw.get('Tên khách hàng', pd.Series(dtype=str)).astype(str).str.strip()
        customers['phone'] = cust_raw.get('Điện thoại', pd.Series(dtype=str)).astype(str).str.strip()
        customers['address'] = cust_raw.get('Địa chỉ', pd.Series(dtype=str)).astype(str).str.strip()
        customers['group'] = cust_raw.get('Nhóm khách hàng', pd.Series(dtype=str)).astype(str).str.strip()
        customers['register_date'] = pd.NaT

    # 3. Stock Snapshot
    stock_raw = table(raw, 'BaoCaoTonKho.xlsx::Sheet1', 0)
    stock = pd.DataFrame()
    if not stock_raw.empty:
        stock['product_code'] = stock_raw.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
        stock['product_name'] = stock_raw.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip()
        stock['unit'] = stock_raw.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip()
        stock['qty_base'] = number_series(stock_raw.get('Tồn cuối kỳ', pd.Series(dtype=float)))
        stock['as_of'] = pd.NaT

    # 4. Purchases & Details
    purch_headers = table(raw, 'DanhSachNhapHang.xlsx::Sheet1', 0)
    purch_det = table(raw, 'DanhSachChiTietNhapHang.xlsx::Sheet1', 0)
    purchases = pd.DataFrame()
    if not purch_det.empty:
        p_merged = purch_det.merge(purch_headers, on='Mã nhập hàng', how='left', suffixes=('', '_hdr'))
        purchases['receipt_id'] = p_merged.get('Mã nhập hàng', pd.Series(dtype=str)).astype(str).str.strip()
        purchases['receipt_date'] = date_series(p_merged.get('Thời gian', pd.Series(dtype=str)))
        purchases['supplier'] = p_merged.get('Mã NCC', pd.Series(dtype=str)).astype(str).str.strip()
        purchases['product_code'] = p_merged.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
        purchases['unit'] = p_merged.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip()
        purchases['qty'] = number_series(p_merged.get('Số lượng', pd.Series(dtype=float)))
        
        purchases['factor'] = purchases['unit'].map(lambda u: unit_factors.get(str(u).lower().strip(), 1.0))
        purchases['qty_base'] = purchases['qty'] * purchases['factor']
        purchases['unit_cost'] = number_series(p_merged.get('Đơn giá', pd.Series(dtype=float)))
        purchases['amount'] = purchases['qty'] * purchases['unit_cost']
        purchases['cancelled'] = False
        purchases['note'] = None

    # 5. Orders (Concatenating monthly sheets)
    order_sheets = [k for k in raw.keys() if 'DanhSachHoaDon.xlsx::' in k]
    order_list = []
    for skey in order_sheets:
        df_sh = table(raw, skey, 0)
        if not df_sh.empty:
            df_sh['_src'] = skey
            order_list.append(df_sh)
    
    orders_raw = pd.concat(order_list, ignore_index=True) if order_list else pd.DataFrame()
    pb_raw = table(raw, 'DanhSachHoaDonPhongBan.xlsx::Sheet1', 0)

    orders = pd.DataFrame()
    if not orders_raw.empty:
        orders['order_id'] = orders_raw.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip()
        orders['order_date'] = date_series(orders_raw.get('Thời gian', pd.Series(dtype=str)))
        orders['order_time'] = pd.to_datetime(orders_raw.get('Thời gian tạo', pd.Series(dtype=str)), errors='coerce')
        
        raw_status = orders_raw.get('Trạng thái', pd.Series(dtype=str)).astype(str).str.strip().str.lower()
        status_map = {
            'xong': 'hoàn thành',
            'thành công': 'hoàn thành',
            'hủy': 'huỷ',
            'huỷ đơn': 'huỷ',
            'hàng trả về': 'trả hàng',
            'đổi trả': 'trả hàng',
            'đang giao hàng': 'đang giao'
        }
        orders['status'] = raw_status.map(status_map).fillna('hoàn thành')
        
        orders['customer_id'] = orders_raw.get('Mã KH', pd.Series(dtype=str))
        orders['customer_id'] = orders['customer_id'].where(orders['customer_id'].notna() & (orders['customer_id'].astype(str).str.strip() != ''), None)
        
        orders['customer_name'] = orders_raw.get('Khách hàng', pd.Series(dtype=str)).fillna('Khách lẻ').astype(str).str.strip()
        
        orders['goods_total'] = number_series(orders_raw.get('Tổng tiền hàng', pd.Series(dtype=float)))
        orders['order_discount'] = number_series(orders_raw.get('Giảm giá', pd.Series(dtype=float)))
        orders['total_payable'] = number_series(orders_raw.get('Tổng sau giảm giá', pd.Series(dtype=float)))
        
        paid_col = number_series(orders_raw.get('Khách đã trả', pd.Series(dtype=float)))
        orders['paid_at_purchase'] = paid_col
        
        if not pb_raw.empty:
            pb_sub = pb_raw[['Mã hóa đơn', 'Phòng/Bàn', 'Khu vực', 'Số khách']].copy()
            pb_sub.columns = ['order_id', 'table', 'area', 'guest_count']
            orders = orders.merge(pb_sub, on='order_id', how='left')

    # 6. Lines (DanhSachHoaDonChiTiet.xlsx)
    line_raw = table(raw, 'DanhSachHoaDonChiTiet.xlsx::Sheet1', 0)
    lines = pd.DataFrame()
    if not line_raw.empty:
        lines['order_id'] = line_raw.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip()
        lines['line_no'] = number_series(line_raw.get('STT', pd.Series(dtype=float)))
        lines['product_code'] = line_raw.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
        lines['product_name'] = line_raw.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip()
        lines['qty'] = number_series(line_raw.get('Số lượng', pd.Series(dtype=float)))
        lines['unit_price'] = number_series(line_raw.get('Đơn giá', pd.Series(dtype=float)))
        lines['line_discount'] = number_series(line_raw.get('Giảm giá', pd.Series(dtype=float)))
        lines['amount'] = number_series(line_raw.get('Thành tiền', pd.Series(dtype=float)))
        
        qty_qquy = number_series(line_raw.get('Số lượng quy đổi', pd.Series(dtype=float)))
        lines['qty_base'] = qty_qquy.fillna(lines['qty'])
        lines['factor'] = np.where(lines['qty'] > 0, lines['qty_base'] / lines['qty'], 1.0)
        
        # Drop exact duplicate rows within an order using correct subset column names present in `lines`
        lines = lines.drop_duplicates(subset=['order_id', 'product_code', 'qty', 'unit_price', 'amount', 'line_no']).reset_index(drop=True)

    # Required default tables
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
    expenses = pd.DataFrame(columns=['date', 'category', 'amount', 'note'])
    units = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor', 'price'])
    staff = pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date'])
    installments = pd.DataFrame(columns=['order_id', 'customer_id', 'due_date', 'amount_due', 'paid_amount', 'paid_date'])
    warranty = pd.DataFrame(columns=['date', 'order_id', 'imei', 'product_name', 'customer_name'])
    cash_shifts = pd.DataFrame(columns=['date', 'shift', 'cash_amount'])
    suppliers = pd.DataFrame(columns=['supplier_id', 'supplier_name'])
    debts = pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount', 'paid_date'])
    debt_terms = pd.DataFrame(columns=['order_id', 'days', 'due_date'])
    lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])
    lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])
    price_history = pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    deliveries = pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver'])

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
