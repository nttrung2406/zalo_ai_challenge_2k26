import pandas as pd
import numpy as np
import re

NOTES = """
Business biz_106 (Coffee Shop POS Data).
Covered tables:
- orders: derived from DanhSachHoaDon.xlsx (Sheet1).
  - order_id: 'Mã hóa đơn' (e.g. 'ORD000001').
  - order_date: parsed from 'Thời gian' (date-first).
  - order_time: parsed from 'Thời gian tạo' (full datetime).
  - customer_id: 'Mã KH' (None if blank or walk-in).
  - customer_name: 'Khách hàng' ('Khách lẻ' for walk-ins).
  - goods_total: 'Tổng tiền hàng'.
  - order_discount: 'Giảm giá'.
  - total_payable: 'Tổng sau giảm giá'.
  - paid_at_purchase: Omitted per instruction (since a payments table / SoQuy already covers it and to prevent double counting).
  - payment_raw & payment_method: 'Phương thức thanh toán' normalized ('Tiền mặt' -> 'tiền mặt', 'Chuyển khoản' -> 'chuyển khoản', 'Ví điện tử' -> 'ví điện tử', 'Thu hộ (COD)' -> 'cod', 'Ghi nợ' -> 'ghi nợ').
  - status: mapped from 'Trạng thái' ('xong', 'Hoàn thành' -> 'hoàn thành'; 'hủy đơn', 'Đã hủy' -> 'huỷ'; 'trả lại', 'Hoàn trả' -> 'trả hàng'; 'Đang giao dịch' -> 'đang giao').

- lines: derived from DanhSachHoaDonChiTiet_1.xlsx and DanhSachHoaDonChiTiet_2.xlsx.
  - order_id, line_no ('STT'), product_code ('Mã hàng'), product_name ('Tên hàng'), unit ('Đơn vị tính'), qty ('Số lượng'), unit_price ('Đơn giá'), line_discount ('Giảm giá'), amount ('Thành tiền'), qty_base ('Số lượng quy đổi'), cost_unit ('Giá vốn').
  - Export duplicates (exact duplicate rows within the same order) are dropped.
  - Product names normalized to canonical catalog names to fix spelling/case variants.
  - Cancelled/returned order lines remain in lines.

- products: derived from DanhSachSanPham.xlsx.
  - product_code ('Mã hàng'), product_name ('Tên hàng'), group ('Nhóm hàng(3 Cấp)'), base_unit ('ĐVT'), price ('Giá bán'), cost_base ('Giá vốn'), active ('Đang kinh doanh').

- units: unit conversions. DanhSachDonViTinh.xlsx has 2 items with conversion factor to base units.

- customers: derived from DanhSachKhachHang.xlsx.
  - customer_id ('Mã khách hàng'), customer_name ('Tên khách hàng'), phone ('Điện thoại'), register_date / birth_date ('Ngày sinh').
  - Note: 'Loại hình khách' ('Cá nhân') is omitted from customers.group since it's a constant for all rows with no source variation.

- payments: derived from SoQuy.xlsx.
  - payment_id ('Mã phiếu'), pay_time ('Thời gian'), order_id ('Mã hóa đơn'), method ('Phương thức thanh toán'), amount ('Giá trị').

- purchases & receipt lines: derived from DanhSachNhapHang.xlsx & DanhSachChiTietNhapHang.xlsx.
  - receipt_id ('Mã nhập hàng'), receipt_date ('Thời gian'), supplier ('Mã NCC'), amount ('Cần trả NCC').
  - Detail: receipt_id, line_no ('STT'), product_code ('Mã hàng'), unit ('ĐVT'), qty ('Số lượng'), unit_cost ('Đơn giá').

- stock: derived from BaoCaoTonKho.xlsx.
  - product_code ('Mã hàng'), product_name ('Tên hàng'), unit ('ĐVT'), qty_base ('Tồn cuối kỳ').

Date range of data: 2025-02-01 to 2026-09-14.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    # 1. Products
    prod_raw = table(raw, 'DanhSachSanPham.xlsx::Sheet1', 0)
    products = pd.DataFrame({
        'product_code': prod_raw['Mã hàng'].astype(str).str.strip(),
        'product_name': prod_raw['Tên hàng'].astype(str).str.strip(),
        'group': prod_raw['Nhóm hàng(3 Cấp)'].astype(str).str.strip(),
        'base_unit': prod_raw['ĐVT'].astype(str).str.strip(),
        'price': number_series(prod_raw['Giá bán']),
        'cost_base': number_series(prod_raw['Giá vốn']),
        'active': prod_raw['Đang kinh doanh'].astype(str).str.lower().isin(['true', '1', 'yes'])
    })

    # Build a mapping from normalized product name/code to canonical product name
    canonical_name_map = dict(zip(products['product_code'], products['product_name']))
    # Also map variant names to canonical names using norm_key or direct mapping
    name_to_canon = {}
    for _, row in products.iterrows():
        p_name = row['product_name']
        name_to_canon[norm_key(p_name)] = p_name
        name_to_canon[p_name] = p_name

    # Additional manual mappings for variants seen in lines
    extra_variants = {
        'Cà phê muối (M)': 'Cà phê muối (M)',
        'CÀ PHÊ MUỐI (M)': 'Cà phê muối (M)',
        'Cold brew (L)': 'Cold brew (L)',
        'Cold brew (M)': 'Cold brew (M)',
        'Cold Brew (m)': 'Cold brew (M)',
        'Cold  brew (L)': 'Cold brew (L)',
    }

    def standardize_prod_name(name):
        if not name:
            return name
        s_name = str(name).strip()
        if s_name in extra_variants:
            return extra_variants[s_name]
        nk = norm_key(s_name)
        if nk in name_to_canon:
            return name_to_canon[nk]
        return s_name

    # 2. Units (DanhSachDonViTinh.xlsx)
    try:
        unit_raw = table(raw, 'DanhSachDonViTinh.xlsx::Sheet1', 0)
        units = pd.DataFrame({
            'product_code': unit_raw['Mã hàng'].astype(str).str.strip(),
            'unit': unit_raw['ĐVT'].astype(str).str.strip(),
            'factor': number_series(unit_raw['Quy đổi']),
            'price': number_series(unit_raw['Giá bán'])
        })
        units = units.merge(products[['product_code', 'product_name']], on='product_code', how='left')
    except Exception:
        units = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor', 'price'])

    # 3. Customers
    cust_raw = table(raw, 'DanhSachKhachHang.xlsx::Sheet1', 0)
    names = []
    phones = []
    for val in cust_raw['Tên khách hàng']:
        n, p = split_phone(str(val) if pd.notnull(val) else '')
        names.append(n)
        phones.append(p)
    
    customers = pd.DataFrame({
        'customer_id': cust_raw['Mã khách hàng'].astype(str).str.strip(),
        'customer_name': names,
        'phone': cust_raw['Điện thoại'].astype(str).str.strip().combine_first(pd.Series(phones)),
        'gender': None,
        'address': None,
        'register_date': date_series(cust_raw['Ngày sinh']) if 'Ngày sinh' in cust_raw.columns else pd.NaT
        # 'group' omitted per data quality warning (constant 'Cá nhân' for all rows without true source variation)
    })

    # 4. Orders
    ord_raw = table(raw, 'DanhSachHoaDon.xlsx::Sheet1', 2)
    ord_raw = ord_raw[ord_raw['Mã hóa đơn'].notnull() & (ord_raw['Mã hóa đơn'].astype(str).str.strip() != '')].copy()
    
    status_map = {
        'xong': 'hoàn thành',
        'Hoàn thành': 'hoàn thành',
        'hủy đơn': 'huỷ',
        'Đã hủy': 'huỷ',
        'trả lại': 'trả hàng',
        'Hoàn trả': 'trả hàng',
        'Đang giao dịch': 'đang giao'
    }
    
    pay_map = {
        'Tiền mặt': 'tiền mặt',
        'Chuyển khoản': 'chuyển khoản',
        'Ví điện tử': 'ví điện tử',
        'Thu hộ (COD)': 'cod',
        'Ghi nợ': 'ghi nợ'
    }

    raw_status = ord_raw['Trạng thái'].astype(str).str.strip()
    mapped_status = raw_status.map(status_map).fillna('hoàn thành')

    orders = pd.DataFrame({
        'order_id': ord_raw['Mã hóa đơn'].astype(str).str.strip(),
        'order_date': date_series(ord_raw['Timestamp'] if 'Timestamp' in ord_raw.columns else ord_raw['Thời gian']),
        'order_time': pd.to_datetime(ord_raw['Thời gian tạo'], errors='coerce'),
        'status': mapped_status,
        'customer_id': ord_raw['Mã KH'].astype(str).str.strip().replace({'nan': None, 'None': None}),
        'customer_name': ord_raw['Khách hàng'].astype(str).str.strip(),
        'payment_method': ord_raw['Phương thức thanh toán'].astype(str).str.strip().map(pay_map).fillna('khác'),
        'payment_raw': ord_raw['Phương thức thanh toán'].astype(str).str.strip(),
        'goods_total': money_series(ord_raw['Tổng tiền hàng']),
        'order_discount': money_series(ord_raw['Giảm giá']),
        'total_payable': money_series(ord_raw['Tổng sau giảm giá'])
        # paid_at_purchase omitted per contract because payments table (SoQuy.xlsx) covers payments
    })
    orders['customer_id'] = orders['customer_id'].apply(lambda x: None if x in [None, 'nan', 'None', ''] else x)

    # 5. Lines
    lines_raw_1 = table(raw, 'DanhSachHoaDonChiTiet_1.xlsx::Sheet1', 2)
    lines_raw_2 = table(raw, 'DanhSachHoaDonChiTiet_2.xlsx::Sheet1', 2)
    lines_raw = pd.concat([lines_raw_1, lines_raw_2], ignore_index=True)
    lines_raw = lines_raw[lines_raw['Mã hóa đơn'].notnull() & (lines_raw['Mã hóa đơn'].astype(str).str.strip() != '')].copy()

    prod_names = lines_raw['Tên hàng'].apply(standardize_prod_name)

    lines = pd.DataFrame({
        'order_id': lines_raw['Mã hóa đơn'].astype(str).str.strip(),
        'line_no': number_series(lines_raw['STT']),
        'product_code': lines_raw['Mã hàng'].astype(str).str.strip(),
        'product_name': prod_names,
        'unit': lines_raw['Đơn vị tính'].astype(str).str.strip(),
        'qty': number_series(lines_raw['Số lượng']),
        'unit_price': money_series(lines_raw['Đơn giá']),
        'line_discount': money_series(lines_raw['Giảm giá']),
        'amount': money_series(lines_raw['Thành tiền']),
        'qty_base': number_series(lines_raw['Số lượng quy đổi']),
        'cost_unit': money_series(lines_raw['Giá vốn'])
    })
    lines = lines.drop_duplicates()

    # 6. Payments
    pay_raw = table(raw, 'SoQuy.xlsx::Sheet1', 0)
    payments = pd.DataFrame({
        'order_id': pay_raw['Mã hóa đơn'].astype(str).str.strip(),
        'pay_time': pd.to_datetime(pay_raw['Thời gian'], errors='coerce'),
        'amount': money_series(pay_raw['Giá trị']),
        'method': pay_raw['Phương thức thanh toán'].astype(str).str.strip().map(pay_map).fillna('khác'),
        'note': None
    })

    # 7. Purchases
    pur_hdr = table(raw, 'DanhSachNhapHang.xlsx::Sheet1', 0)
    pur_dtl = table(raw, 'DanhSachChiTietNhapHang.xlsx::Sheet1', 0)
    
    pur_hdr_clean = pd.DataFrame({
        'receipt_id': pur_hdr['Mã nhập hàng'].astype(str).str.strip(),
        'receipt_date': date_series(pur_hdr['Thời gian']),
        'supplier': pur_hdr['Mã NCC'].astype(str).str.strip(),
        'amount': money_series(pur_hdr['Cần trả NCC']),
        'cancelled': False
    })
    
    pur_dtl_clean = pd.DataFrame({
        'receipt_id': pur_dtl['Mã nhập hàng'].astype(str).str.strip(),
        'product_code': pur_dtl['Mã hàng'].astype(str).str.strip(),
        'unit': pur_dtl['ĐVT'].astype(str).str.strip(),
        'qty': number_series(pur_dtl['Số lượng']),
        'unit_cost': money_series(pur_dtl['Đơn giá'])
    })
    pur_dtl_clean['qty_base'] = pur_dtl_clean['qty']
    pur_dtl_clean['amount'] = pur_dtl_clean['qty'] * pur_dtl_clean['unit_cost']
    
    purchases = pur_dtl_clean.merge(pur_hdr_clean[['receipt_id', 'receipt_date', 'supplier', 'cancelled']], on='receipt_id', how='left')

    # 8. Stock
    stock_raw = table(raw, 'BaoCaoTonKho.xlsx::Sheet1', 0)
    stock = pd.DataFrame({
        'product_code': stock_raw['Mã hàng'].astype(str).str.strip(),
        'product_name': stock_raw['Tên hàng'].astype(str).str.strip(),
        'unit': stock_raw['ĐVT'].astype(str).str.strip(),
        'qty_base': number_series(stock_raw['Tồn cuối kỳ'])
    })

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'customers': customers,
        'payments': payments,
        'purchases': purchases,
        'stock': stock
    }
