import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
Business biz_120 data notes (Pharmacy / Retail Store):
- Date range: 01/01/2025 to 12/06/2026.
- Data tables loaded:
  1. orders: Sales invoices extracted from `DanhSachHoaDon.xlsx` (monthly sheets).
     - order_id: 'Mã hóa đơn'
     - order_date & order_time: Parsed from 'Thời gian' / 'Thời gian tạo'
     - status: Mapped from 'Trạng thái' ('Thành công', 'ok' -> 'hoàn thành', 'Huỷ đơn', 'hủy đơn' -> 'huỷ', 'Đã trả hàng', 'trả hàng' -> 'trả hàng', 'Đang xử lý' -> 'đang giao').
     - customer_id: 'Mã KH'
     - customer_name: 'Khách hàng'
     - goods_total: 'Tổng tiền hàng'
     - order_discount: 'Giảm giá'
     - paid_at_purchase: 'Khách đã trả'
     - channel: 'Kênh bán'
  2. lines: Order item details from `DanhSachHoaDonChiTiet.xlsx`.
     - order_id, product_code ('Mã hàng'), product_name ('Tên hàng'), unit_price ('Đơn giá'), line_discount ('Giảm giá'), amount ('Thành tiền'), qty ('Số lượng'), qty_base ('Số lượng quy đổi').
  3. products: Product catalog from `DanhSachSanPham.xlsx` and `DanhSachThuoc.xlsx`.
     - product_code, product_name, group ('Nhóm hàng(3 Cấp)'), price ('Giá bán'), base_unit ('ĐVT'), cost_base ('Giá vốn'), active_ingredient ('Hoạt chất'), is_rx ('Thuốc kê đơn').
  4. units: Unit conversion rules derived from the business README.
  5. customers: Customer list from `DanhSachKhachHang.xlsx`.
  6. stock: Final stock snapshot from `BaoCaoTonKho.xlsx`.
  7. purchases: Goods receipts from `DanhSachNhapHang.xlsx` and `DanhSachChiTietNhapHang.xlsx`.
  8. lots: Lot inventory details from `DanhSachLoHang.xlsx`.
  9. lot_sales: Lot allocation per order from `DanhSachHoaDonChiTietLo.xlsx`.
- Limitations: No staff codes/names in sales invoices, no direct expense book, no installment schedule sheets.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    # 1. Products Catalog
    df_prod_raw = table(raw, 'DanhSachSanPham.xlsx::Sheet1', 0)
    df_thuoc_raw = table(raw, 'DanhSachThuoc.xlsx::Sheet1', 0)
    
    products_cols = {
        'Mã hàng': 'product_code',
        'Tên hàng': 'product_name',
        'Nhóm hàng(3 Cấp)': 'group',
        'ĐVT': 'base_unit',
        'Giá bán': 'price',
        'Giá vốn': 'cost_base',
        'Thời gian tạo': 'created_at'
    }
    products = df_prod_raw[[c for c in products_cols if c in df_prod_raw.columns]].rename(columns=products_cols).copy()
    if not products.empty:
        products['is_goods'] = True
        products['active'] = True
        products['price'] = money_series(products['price'])
        products['cost_base'] = money_series(products['cost_base'])
        if 'Mã hàng' in df_thuoc_raw.columns:
            df_thuoc = df_thuoc_raw.rename(columns={'Mã hàng': 'product_code', 'Hoạt chất': 'active_ingredient', 'Thuốc kê đơn': 'is_rx'})
            df_thuoc['is_rx'] = df_thuoc['is_rx'].astype(str).str.lower().isin(['true', '1', 'yes'])
            products = products.merge(df_thuoc[['product_code', 'active_ingredient', 'is_rx']], on='product_code', how='left')
        if 'is_rx' not in products.columns:
            products['is_rx'] = False

    # 2. Customers
    df_cust_raw = table(raw, 'DanhSachKhachHang.xlsx::Sheet1', 0)
    cust_cols = {
        'Mã khách hàng': 'customer_id',
        'Tên khách hàng': 'customer_name',
        'Điện thoại': 'phone',
        'Địa chỉ': 'address',
        'Mã số thuế': 'tax_code'
    }
    customers = df_cust_raw[[c for c in cust_cols if c in df_cust_raw.columns]].rename(columns=cust_cols).copy()

    # 3. Units Conversion Table (derived from README)
    units_data = [
        ("SP0001", "PANADOL EXTRA HỘP 15 VỈ X 12 VIÊN", "vỉ", 12),
        ("SP0001", "PANADOL EXTRA HỘP 15 VỈ X 12 VIÊN", "hộp", 180),
        ("SP0002", "Hapacol 250 hộp 24 gói", "hộp", 24),
        ("SP0003", "Panadol 500mg hộp 10 vỉ x 12 viên", "vỉ", 12),
        ("SP0003", "Panadol 500mg hộp 10 vỉ x 12 viên", "hộp", 120),
        ("SP0004", "Tiffy Dey hộp 25 vỉ x 4 viên", "vỉ", 4),
        ("SP0004", "Tiffy Dey hộp 25 vỉ x 4 viên", "hộp", 100),
        ("SP0005", "Nước muối sinh lý Natri clorid 0,9% Vĩnh Phúc chai 500ml", "lốc", 10),
        ("SP0006", "Berberin 100mg Mekophar chai 100 viên", "chai", 100),
        ("SP0013", "Efferalgan 500mg viên sủi hộp 4 vỉ x 4 viên", "vỉ", 4),
        ("SP0013", "Efferalgan 500mg viên sủi hộp 4 vỉ x 4 viên", "hộp", 16),
        ("SP0016", "Amoxicillin 500mg Domesco hộp 10 vỉ x 10 viên", "vỉ", 10),
        ("SP0016", "Amoxicillin 500mg Domesco hộp 10 vỉ x 10 viên", "hộp", 100),
    ]
    units = pd.DataFrame(units_data, columns=['product_code', 'product_name', 'unit', 'factor'])

    # 4. Orders
    order_sheet_keys = [k for k in raw.keys() if 'DanhSachHoaDon.xlsx' in k]
    df_orders_raw = stack(raw, order_sheet_keys, 0)
    if not df_orders_raw.empty:
        df_orders_raw['order_date'] = date_series(df_orders_raw['Thời gian'])
        df_orders_raw['order_time'] = pd.to_datetime(df_orders_raw['Thời gian tạo'], errors='coerce')
        
        status_map = {
            'thành công': 'hoàn thành',
            'ok': 'hoàn thành',
            'huỷ đơn': 'huỷ',
            'hủy đơn': 'huỷ',
            'đã trả hàng': 'trả hàng',
            'trả hàng': 'trả hàng',
            'đang xử lý': 'đang giao'
        }
        raw_status = df_orders_raw['Trạng thái'].astype(str).str.strip().str.lower()
        df_orders_raw['status'] = raw_status.map(status_map).fillna('hoàn thành')
        
        df_orders_raw['order_id'] = df_orders_raw['Mã hóa đơn'].astype(str).str.strip()
        df_orders_raw['customer_id'] = df_orders_raw['Mã KH'].astype(str).str.strip()
        df_orders_raw['customer_id'] = df_orders_raw['customer_id'].replace(['nan', 'None', ''], None)
        df_orders_raw['customer_name'] = df_orders_raw['Khách hàng'].astype(str).str.strip()
        df_orders_raw['goods_total'] = money_series(df_orders_raw['Tổng tiền hàng'])
        df_orders_raw['order_discount'] = money_series(df_orders_raw['Giảm giá'])
        df_orders_raw['paid_at_purchase'] = money_series(df_orders_raw['Khách đã trả'])
        df_orders_raw['channel'] = df_orders_raw['Kênh bán'].astype(str).str.strip()
        
        orders_cols = ['order_id', 'order_date', 'order_time', 'status', 'customer_id', 'customer_name', 
                       'goods_total', 'order_discount', 'paid_at_purchase', 'channel']
        orders = df_orders_raw[[c for c in orders_cols if c in df_orders_raw.columns]].drop_duplicates(subset=['order_id']).copy()
    else:
        orders = pd.DataFrame(columns=['order_id', 'order_date', 'status', 'goods_total'])

    # 5. Lines
    df_lines_raw = table(raw, 'DanhSachHoaDonChiTiet.xlsx::Sheet1', 0)
    if not df_lines_raw.empty:
        df_lines_raw['order_id'] = df_lines_raw['Mã hóa đơn'].astype(str).str.strip()
        df_lines_raw['product_code'] = df_lines_raw['Mã hàng'].astype(str).str.strip()
        df_lines_raw['product_name'] = df_lines_raw['Tên hàng'].astype(str).str.strip()
        df_lines_raw['qty'] = number_series(df_lines_raw['Số lượng'])
        df_lines_raw['unit_price'] = money_series(df_lines_raw['Đơn giá'])
        df_lines_raw['line_discount'] = money_series(df_lines_raw['Giảm giá'])
        df_lines_raw['amount'] = money_series(df_lines_raw['Thành tiền'])
        df_lines_raw['qty_base'] = number_series(df_lines_raw['Số lượng quy đổi'])
        df_lines_raw['is_fee'] = False
        df_lines_raw['is_topping'] = False
        
        # Standardize product_name using the product catalog mapping if available
        if not products.empty:
            prod_name_map = dict(zip(products['product_code'], products['product_name']))
            df_lines_raw['product_name'] = df_lines_raw['product_code'].map(prod_name_map).fillna(df_lines_raw['product_name'])

        lines_cols = ['order_id', 'product_code', 'product_name', 'qty', 'unit_price', 'line_discount', 'amount', 'qty_base', 'is_fee', 'is_topping']
        lines = df_lines_raw[[c for c in lines_cols if c in df_lines_raw.columns]].drop_duplicates().copy()
    else:
        lines = pd.DataFrame(columns=['order_id', 'product_code', 'product_name', 'qty', 'amount', 'qty_base'])

    # 6. Purchases & Details
    df_pur_raw = table(raw, 'DanhSachNhapHang.xlsx::Sheet1', 0)
    df_puredet_raw = table(raw, 'DanhSachChiTietNhapHang.xlsx::Sheet1', 0)
    
    if not df_pur_raw.empty and not df_puredet_raw.empty:
        df_pur_raw['receipt_id'] = df_pur_raw['Mã nhập hàng'].astype(str).str.strip()
        df_pur_raw['receipt_date'] = date_series(df_pur_raw['Thời gian'])
        df_pur_raw['supplier'] = df_pur_raw['Mã NCC'].astype(str).str.strip()
        
        df_puredet_raw['receipt_id'] = df_puredet_raw['Mã nhập hàng'].astype(str).str.strip()
        df_puredet_raw['product_code'] = df_puredet_raw['Mã hàng'].astype(str).str.strip()
        df_puredet_raw['unit'] = df_puredet_raw['ĐVT'].astype(str).str.strip()
        df_puredet_raw['qty'] = number_series(df_puredet_raw['Số lượng'])
        df_puredet_raw['unit_cost'] = money_series(df_puredet_raw['Đơn giá'])
        df_puredet_raw['lot_id'] = df_puredet_raw['Lô'].astype(str).str.strip()
        df_puredet_raw['expiry'] = date_series(df_puredet_raw['Hạn sử dụng'])
        
        purchases = df_puredet_raw.merge(df_pur_raw[['receipt_id', 'receipt_date', 'supplier']], on='receipt_id', how='left')
        purchases['qty_base'] = purchases['qty']
        purchases['factor'] = 1.0
        purchases['amount'] = purchases['qty'] * purchases['unit_cost']
        purchases['cancelled'] = False
        purchases_cols = ['receipt_id', 'receipt_date', 'supplier', 'product_code', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'lot_id', 'expiry']
        purchases = purchases[[c for c in purchases_cols if c in purchases.columns]].copy()
    else:
        purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'product_code', 'qty', 'unit_cost'])

    # 7. Stock
    df_stock_raw = table(raw, 'BaoCaoTonKho.xlsx::Sheet1', 0)
    if not df_stock_raw.empty:
        stock = df_stock_raw.rename(columns={
            'Mã hàng': 'product_code',
            'Tên hàng': 'product_name',
            'ĐVT': 'unit',
            'Tồn cuối kỳ': 'qty_base'
        })[['product_code', 'product_name', 'unit', 'qty_base']].copy()
        stock['qty_base'] = number_series(stock['qty_base'])
    else:
        stock = pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'unit'])

    # 8. Lots
    df_lots_raw = table(raw, 'DanhSachLoHang.xlsx::Sheet1', 0)
    if not df_lots_raw.empty:
        lots = df_lots_raw.rename(columns={
            'Mã nhập hàng': 'receipt_id',
            'Mã hàng': 'product_code',
            'Lô': 'lot_id',
            'Hạn sử dụng': 'expiry',
            'Số lượng (ĐVT cơ bản)': 'qty_base_in'
        })[['receipt_id', 'product_code', 'lot_id', 'expiry', 'qty_base_in']].copy()
        lots['expiry'] = date_series(lots['expiry'])
        lots['qty_base_in'] = number_series(lots['qty_base_in'])
    else:
        lots = pd.DataFrame(columns=['lot_id', 'product_code', 'receipt_id', 'expiry', 'qty_base_in'])

    # 9. Lot Sales
    df_lotsales_raw = table(raw, 'DanhSachHoaDonChiTietLo.xlsx::Sheet1', 0)
    if not df_lotsales_raw.empty:
        lot_sales = df_lotsales_raw.rename(columns={
            'Mã hóa đơn': 'order_id',
            'STT': 'line_no',
            'Lô': 'lot_id',
            'Số lượng (ĐVT cơ bản)': 'qty_base',
            'Số lượng trả (ĐVT cơ bản)': 'qty_base_returned'
        })[['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned']].copy()
    else:
        lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])

    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'note'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'qty', 'amount', 'reason'])
    expenses = pd.DataFrame(columns=['date', 'category', 'amount', 'note'])
    staff = pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date'])
    installments = pd.DataFrame(columns=['order_id', 'due_date', 'amount_due'])
    warranty = pd.DataFrame(columns=['date', 'order_id', 'product_name', 'customer_name'])
    cash_shifts = pd.DataFrame(columns=['date', 'shift', 'cash_amount'])
    suppliers = pd.DataFrame(columns=['supplier_id', 'supplier_name'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id'])
    price_history = pd.DataFrame(columns=['product_code', 'start_date', 'price', 'unit'])
    debts = pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount'])
    debt_terms = pd.DataFrame(columns=['order_id', 'days', 'due_date'])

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
        'deliveries': pd.DataFrame(columns=['order_id', 'delivery_date', 'product_code', 'qty']),
        'debt_terms': debt_terms,
        'debts': debts,
        'staff': staff,
        'installments': installments,
        'warranty': warranty,
        'cash_shifts': cash_shifts,
        'suppliers': suppliers
    }
