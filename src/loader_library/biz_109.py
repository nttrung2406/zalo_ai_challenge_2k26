# -*- coding: utf-8 -*-
import re
import pandas as pd
import numpy as np

NOTES = """
Biz 109 - Vietnamese POS & Sales Export Analysis Module
======================================================
1. Coverage & Range:
   - Data covers sales, products, customers, stock, purchases, and cash/payment transactions up to 2025-08-05.
   - Sheet sources from `DuLieuBanHang.xlsx` and `DanhSachHoaDonChiTiet.xlsx`.

2. Canonical Tables Produced:
   - `orders`: One row per sales order/invoice (`DanhSachHoaDon`).
     - Status mapped explicitly from raw statuses:
       - 'đã lấy', 'Hoàn thành' -> 'hoàn thành'
       - 'hủy đơn', 'Đã huỷ' -> 'huỷ'
       - 'trả hàng', 'Đã trả hàng' -> 'trả hàng'
       - 'Đang xử lý' -> 'đang giao'
     - Payment methods normalized ('tiền mặt', 'chuyển khoản', 'ghi nợ', 'ví điện tử', 'cod').
     - `paid_at_purchase` is omitted per contract since `payments` (SoQuy) handles the payment records.
   - `lines`: Order details (`DanhSachHoaDonChiTiet`).
     - Includes base quantity mapping (`Số lượng quy đổi`), unit prices, amounts, and cost prices.
     - Product names are cleaned and standardized to map variants to official catalog names.
   - `products`: Product catalog (`DanhSachSanPham`) with grouping and cost/sell prices.
   - `units`: Unit conversions (`DanhSachDonViTinh`) specifying factors and prices per unit.
   - `customers`: Customer directory (`DanhSachKhachHang`) with phone, group, and creation date.
   - `payments`: Cash flow and payment records (`SoQuy`), linking payment receipts to orders.
   - `purchases`: Goods receipt slips (`DanhSachNhapHang`).
   - `stock`: Inventory snapshots (`BaoCaoTonKho`).

3. Judgment Calls & Reconciliation Alignment:
   - Walk-in customers ('kl', 'lẻ', empty) are assigned `customer_id = None` and `customer_name = None`.
   - Lines and product variants are harmonized against the catalog.
"""

def load(raw: dict) -> dict[str, pd.DataFrame]:
    # ----------------------------------------------------
    # 1. Load Products & Unit Conversions
    # ----------------------------------------------------
    df_prod = table(raw, 'DuLieuBanHang.xlsx::DanhSachSanPham', 0)
    products = pd.DataFrame({
        'product_code': df_prod.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'product_name': df_prod.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'group': df_prod.get('Nhóm hàng(3 Cấp)', pd.Series(dtype=str)).astype(str).str.strip(),
        'base_unit': df_prod.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip(),
        'cost_base': number_series(df_prod.get('Giá vốn', pd.Series(dtype=float))),
        'price': number_series(df_prod.get('Giá bán', pd.Series(dtype=float))),
        'active': df_prod.get('Đang kinh doanh', pd.Series(dtype=bool)).astype(bool),
        'is_goods': True
    })

    # Build code-to-name mapping for product harmonization
    code_to_name = dict(zip(products['product_code'], products['product_name']))

    df_dvt = table(raw, 'DuLieuBanHang.xlsx::DanhSachDonViTinh', 0)
    units = pd.DataFrame({
        'product_code': df_dvt.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'product_name': np.nan,
        'unit': df_dvt.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip(),
        'factor': number_series(df_dvt.get('Quy đổi', pd.Series(dtype=float))),
        'price': number_series(df_dvt.get('Giá bán', pd.Series(dtype=float)))
    })

    # ----------------------------------------------------
    # 2. Load Customers
    # ----------------------------------------------------
    df_cust = table(raw, 'DuLieuBanHang.xlsx::DanhSachKhachHang', 0)
    customers = pd.DataFrame({
        'customer_id': df_cust.get('Mã khách hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'customer_name': df_cust.get('Tên khách hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'phone': df_cust.get('Điện thoại', pd.Series(dtype=str)).astype(str).str.strip(),
        'group': df_cust.get('Nhóm khách hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'register_date': date_series(df_cust.get('Ngày tạo', pd.Series(dtype='datetime64[ns]')))
    })

    # ----------------------------------------------------
    # 3. Load Orders
    # ----------------------------------------------------
    df_ord = table(raw, 'DuLieuBanHang.xlsx::DanhSachHoaDon', 0)
    
    def map_status(st):
        if not isinstance(st, str):
            return 'hoàn thành'
        s = st.strip().lower()
        if any(w in s for w in ['huỷ', 'hủy']):
            return 'huỷ'
        if any(w in s for w in ['trả', 'hoàn hàng']):
            return 'trả hàng'
        if 'xử lý' in s or 'chưa' in s:
            return 'đang giao'
        return 'hoàn thành'

    def map_payment(pm):
        if not isinstance(pm, str):
            return 'khác'
        p = pm.strip().lower()
        if 'tiền mặt' in p:
            return 'tiền mặt'
        if 'chuyển khoản' in p:
            return 'chuyển khoản'
        if 'ví điện tử' in p:
            return 'ví điện tử'
        if 'ghi nợ' in p:
            return 'ghi nợ'
        if 'cod' in p or 'thu hộ' in p:
            return 'cod'
        return 'khác'

    raw_status = df_ord.get('Trạng thái', pd.Series(dtype=str))
    status_mapped = raw_status.apply(map_status)

    raw_pm = df_ord.get('Phương thức thanh toán', pd.Series(dtype=str))
    pm_mapped = raw_pm.apply(map_payment)

    cust_name = df_ord.get('Khách hàng', pd.Series(dtype=str)).astype(str).str.strip()
    is_walk = cust_name.isin(['kl', 'lẻ', 'Khách lẻ', '']) | cust_name.isna()
    cust_id_col = df_ord.get('Mã KH', pd.Series(dtype=str))
    customer_id = np.where(is_walk, None, cust_id_col)
    customer_name = np.where(is_walk, None, cust_name)

    orders = pd.DataFrame({
        'order_id': df_ord.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip(),
        'order_date': date_series(df_ord.get('Thời gian', pd.Series(dtype='datetime64[ns]'))),
        'order_time': date_series(df_ord.get('Thời gian tạo', pd.Series(dtype='datetime64[ns]'))),
        'status': status_mapped,
        'customer_id': customer_id,
        'customer_name': customer_name,
        'staff': df_ord.get('Người bán', pd.Series(dtype=str)).astype(str).str.strip(),
        'channel': df_ord.get('Kênh bán', pd.Series(dtype=str)).astype(str).str.strip(),
        'payment_method': pm_mapped,
        'payment_raw': raw_pm,
        'goods_total': money_series(df_ord.get('Tổng tiền hàng', pd.Series(dtype=float))),
        'order_discount': money_series(df_ord.get('Giảm giá', pd.Series(dtype=float))),
        'total_payable': money_series(df_ord.get('Tổng sau giảm giá', pd.Series(dtype=float)))
    })

    # ----------------------------------------------------
    # 4. Load Order Lines (DanhSachHoaDonChiTiet.xlsx)
    # ----------------------------------------------------
    df_lines = table(raw, 'DanhSachHoaDonChiTiet.xlsx::Sheet1', 0)
    
    cols_to_check = ['Mã hóa đơn', 'STT', 'Mã hàng', 'Tên hàng', 'Đơn vị tính', 'Số lượng', 'Đơn giá', 'Giảm giá', 'Thành tiền']
    existing_cols = [c for c in cols_to_check if c in df_lines.columns]
    if existing_cols:
        df_lines = df_lines.drop_duplicates(subset=existing_cols)

    p_codes = df_lines.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
    raw_p_names = df_lines.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip()
    
    # Harmonize product names using the official catalog map where code matches
    mapped_names = p_codes.map(code_to_name)
    final_p_names = np.where(mapped_names.notna(), mapped_names, raw_p_names)

    qty_series = number_series(df_lines.get('Số lượng', pd.Series(dtype=float)))
    qty_base_series = number_series(df_lines.get('Số lượng quy đổi', pd.Series(dtype=float)))
    
    lines = pd.DataFrame({
        'order_id': df_lines.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip(),
        'line_no': number_series(df_lines.get('STT', pd.Series(dtype=float))),
        'product_code': p_codes,
        'product_name': final_p_names,
        'unit': df_lines.get('Đơn vị tính', pd.Series(dtype=str)).astype(str).str.strip(),
        'qty': qty_series,
        'qty_base': qty_base_series,
        'unit_price': money_series(df_lines.get('Đơn giá', pd.Series(dtype=float))),
        'line_discount': money_series(df_lines.get('Giảm giá', pd.Series(dtype=float))),
        'amount': money_series(df_lines.get('Thành tiền', pd.Series(dtype=float))),
        'cost_unit': money_series(df_lines.get('Giá vốn', pd.Series(dtype=float)))
    })
    lines['factor'] = np.where(lines['qty'] > 0, lines['qty_base'] / lines['qty'], 1.0)

    # ----------------------------------------------------
    # 5. Load Payments / SoQuy
    # ----------------------------------------------------
    df_pay = table(raw, 'DuLieuBanHang.xlsx::SoQuy', 0)
    payments = pd.DataFrame({
        'order_id': df_pay.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip(),
        'pay_time': date_series(df_pay.get('Thời gian', pd.Series(dtype='datetime64[ns]'))),
        'amount': money_series(df_pay.get('Giá trị', pd.Series(dtype=float))),
        'method': df_pay.get('Phương thức thanh toán', pd.Series(dtype=str)).astype(str).str.strip()
    })

    # ----------------------------------------------------
    # 6. Load Purchases
    # ----------------------------------------------------
    df_pur = table(raw, 'DuLieuBanHang.xlsx::DanhSachNhapHang', 0)
    purchases = pd.DataFrame({
        'receipt_id': df_pur.get('Mã nhập hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'receipt_date': date_series(df_pur.get('Thời gian', pd.Series(dtype='datetime64[ns]'))),
        'supplier': df_pur.get('Mã NCC', pd.Series(dtype=str)).astype(str).str.strip(),
        'amount': money_series(df_pur.get('Cần trả NCC', pd.Series(dtype=float))),
        'cancelled': False
    })

    # ----------------------------------------------------
    # 7. Load Stock Snapshot
    # ----------------------------------------------------
    df_stock = table(raw, 'DuLieuBanHang.xlsx::BaoCaoTonKho', 0)
    stock = pd.DataFrame({
        'product_code': df_stock.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'product_name': df_stock.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip(),
        'unit': df_stock.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip(),
        'qty_base': number_series(df_stock.get('Tồn cuối kỳ', pd.Series(dtype=float)))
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
