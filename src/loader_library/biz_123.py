import pandas as pd
import numpy as np
import re

NOTES = """
Dữ liệu biz_123 được trích xuất từ cơ sở dữ liệu SQLite của Nhà thuốc Lan (CN1).
Khoảng thời gian dữ liệu: từ 01/01/2025 đến hết 28/06/2026.

Các bảng chuẩn hóa được trích xuất:
1. orders: Gồm các đơn hàng từ bảng don_hang. 
   - order_id: MaHoaDon
   - order_date: Ngày lập đơn (mất phần giờ, trừ các trường hợp chuẩn hóa)
   - order_time: ThoiGianLap
   - status: Chuẩn hóa từ TinhTrang ('completed' -> 'hoàn thành', 'cancelled' -> 'huỷ', 'returned' -> 'trả hàng', 'shipping' -> 'đang giao').
   - customer_id, customer_name, staff, channel, payment_method, payment_raw, goods_total, order_discount, shipping_fee, total_payable, paid_at_purchase.
2. lines: Gồm các chi tiết đơn hàng từ chi_tiet_don.
   - order_id, product_code (MaHangHoa), product_name (tên sản phẩm trong san_pham), unit (DonViTinh), qty (SL), factor (SLQuyDoi / SL), qty_base (SLQuyDoi), unit_price (GiaDonVi), line_discount (ChietKhau), amount (TriGia), cost_unit (GiaVonLucBan).
3. products: Danh mục sản phẩm từ san_pham kết hợp thông tin thuốc từ thong_tin_thuoc.
4. units: Quy đổi đơn vị từ don_vi_sp.
5. customers: Khách hàng từ khach_hang.
6. payments: Phiếu thu từ thanh_toan.
7. purchases: Phiếu nhập từ phieu_nhap và chi_tiet_nhap.
8. returns: Phiếu trả hàng từ tra_hang.
9. stock_moves: Thẻ kho từ the_kho.
10. price_history: Lịch sử giá từ lich_su_gia.
11. lots: Lô hàng từ lo_hang.
12. staff: Nhân viên từ nhan_vien.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    # 1. Chi nhánh (nếu cần context)
    df_chi_nhanh = raw.get('pos.sqlite::chi_nhanh', pd.DataFrame())

    # 2. Nhân viên
    df_nv = raw.get('pos.sqlite::nhan_vien', pd.DataFrame())
    staff_df = pd.DataFrame()
    if not df_nv.empty:
        staff_df = pd.DataFrame({
            'staff_id': df_nv['MaNhanVien'],
            'staff_name': df_nv['TenGoi'],
            'aliases': df_nv['TenGoi'].apply(lambda x: [x]),
            'commission_pct': np.nan,
            'start_date': pd.to_datetime(df_nv['NgayNhanViec'], errors='coerce'),
            'role': df_nv['ChucVu']
        })

    # 3. Khách hàng
    df_kh = raw.get('pos.sqlite::khach_hang', pd.DataFrame())
    customers_df = pd.DataFrame()
    if not df_kh.empty:
        customers_df = pd.DataFrame({
            'customer_id': df_kh['MaKhachHang'],
            'customer_name': df_kh['TenGoi'],
            'phone': df_kh['SoDienThoai'].astype(str),
            'gender': None,
            'address': df_kh['DiaChiLienHe'],
            'register_date': pd.to_datetime(df_kh['TaoLuc'], errors='coerce'),
            'group': df_kh['LoaiKhachHang']
        })

    # 4. Nhà cung cấp
    df_ncc = raw.get('pos.sqlite::nha_cung_cap', pd.DataFrame())
    suppliers_df = pd.DataFrame()
    if not df_ncc.empty:
        suppliers_df = pd.DataFrame({
            'supplier_id': df_ncc['MaNhaCungCap'],
            'supplier_name': df_ncc['TenGoi'],
            'phone': df_ncc['SoDienThoai'].astype(str),
            'address': df_ncc['DiaChiLienHe']
        })

    # 5. Sản phẩm & Thuốc
    df_sp = raw.get('pos.sqlite::san_pham', pd.DataFrame())
    df_thuoc = raw.get('pos.sqlite::thong_tin_thuoc', pd.DataFrame())
    products_df = pd.DataFrame()
    if not df_sp.empty:
        merged_sp = df_sp
        if not df_thuoc.empty:
            merged_sp = pd.merge(df_sp, df_thuoc[['MaHangHoa', 'ThanhPhanChinh', 'BanTheoDon']], on='MaHangHoa', how='left')
        else:
            merged_sp['ThanhPhanChinh'] = None
            merged_sp['BanTheoDon'] = 0

        products_df = pd.DataFrame({
            'product_code': merged_sp['MaHangHoa'],
            'product_name': merged_sp['TenGoi'],
            'group': merged_sp['DanhMuc'],
            'base_unit': merged_sp['DonViCoSo'],
            'cost_base': pd.to_numeric(merged_sp['GiaVonHang'], errors='coerce'),
            'price': pd.to_numeric(merged_sp['GiaBanLe'], errors='coerce'),
            'aliases': merged_sp['TenGoi'].apply(lambda x: [x]),
            'is_rx': merged_sp['BanTheoDon'].fillna(0).astype(bool),
            'active_ingredient': merged_sp['ThanhPhanChinh'],
            'brand': None,
            'size_label': None,
            'is_goods': True,
            'active': merged_sp['ConKinhDoanh'].fillna(1).astype(bool)
        })

    # 6. Đơn vị quy đổi
    df_dv = raw.get('pos.sqlite::don_vi_sp', pd.DataFrame())
    units_df = pd.DataFrame()
    if not df_dv.empty:
        # map product name
        sp_name_map = df_sp.set_index('MaHangHoa')['TenGoi'].to_dict() if not df_sp.empty else {}
        units_df = pd.DataFrame({
            'product_code': df_dv['MaHangHoa'],
            'product_name': df_dv['MaHangHoa'].map(sp_name_map),
            'unit': df_dv['DonViTinh'],
            'factor': pd.to_numeric(df_dv['HeSoQuyDoi'], errors='coerce'),
            'price': pd.to_numeric(df_dv['GiaDonVi'], errors='coerce')
        })

    # 7. Đơn hàng (orders) và Chi tiết (lines)
    df_dh = raw.get('pos.sqlite::don_hang', pd.DataFrame())
    df_ctd = raw.get('pos.sqlite::chi_tiet_don', pd.DataFrame())
    
    orders_df = pd.DataFrame()
    lines_df = pd.DataFrame()

    if not df_dh.empty:
        status_map = {
            'completed': 'hoàn thành',
            'cancelled': 'huỷ',
            'returned': 'trả hàng',
            'shipping': 'đang giao'
        }
        pay_map = {
            'cash': 'tiền mặt',
            'transfer': 'chuyển khoản',
            'ewallet': 'ví điện tử',
            'cod': 'cod',
            'debt': 'ghi nợ'
        }

        # Map staff name
        nv_name_map = df_nv.set_index('MaNhanVien')['TenGoi'].to_dict() if not df_nv.empty else {}
        kh_name_map = df_kh.set_index('MaKhachHang')['TenGoi'].to_dict() if not df_kh.empty else {}

        thoi_gian = pd.to_datetime(df_dh['ThoiGianLap'], errors='coerce')
        
        orders_df = pd.DataFrame({
            'order_id': df_dh['MaHoaDon'],
            'order_date': thoi_gian.dt.normalize(),
            'order_time': thoi_gian,
            'status': df_dh['TinhTrang'].map(status_map).fillna('hoàn thành'),
            'customer_id': df_dh['MaKhachHang'],
            'customer_name': df_dh['MaKhachHang'].map(kh_name_map),
            'staff': df_dh['MaNhanVien'].map(nv_name_map),
            'staff_id': df_dh['MaNhanVien'],
            'channel': df_dh['KenhBanHang'],
            'payment_method': df_dh['PhuongThucTT'].map(pay_map).fillna('khác'),
            'payment_raw': df_dh['PhuongThucTT'],
            'goods_total': pd.to_numeric(df_dh['TongTienHang'], errors='coerce'),
            'order_discount': pd.to_numeric(df_dh['ChietKhau'], errors='coerce'),
            'voucher': 0.0,
            'points_discount': 0.0,
            'shipping_fee': pd.to_numeric(df_dh['PhiVanChuyen'], errors='coerce'),
            'vat': pd.to_numeric(df_dh['ThueGTGT'], errors='coerce'),
            'total_payable': pd.to_numeric(df_dh['TongThanhToan'], errors='coerce'),
            'paid_at_purchase': np.nan,
            'branch': df_dh['MaChiNhanh']
        })

    if not df_ctd.empty:
        # Drop exact duplicates within the same order
        ctd_clean = df_ctd.copy()
        ctd_clean['MaHoaDon'] = ctd_clean['MaHoaDon'].astype(str).str.strip()
        ctd_clean['MaHangHoa'] = ctd_clean['MaHangHoa'].astype(str).str.strip()
        ctd_clean['DonViTinh'] = ctd_clean['DonViTinh'].astype(str).str.strip()
        ctd_clean = ctd_clean.drop_duplicates(subset=['MaHoaDon', 'SoThuTu', 'MaHangHoa', 'DonViTinh', 'SL', 'TriGia'])

        sp_name_map = df_sp.set_index('MaHangHoa')['TenGoi'].to_dict() if not df_sp.empty else {}
        
        sl = pd.to_numeric(ctd_clean['SL'], errors='coerce')
        sl_quy_doi = pd.to_numeric(ctd_clean['SLQuyDoi'], errors='coerce')
        
        lines_df = pd.DataFrame({
            'order_id': ctd_clean['MaHoaDon'],
            'line_no': pd.to_numeric(ctd_clean['SoThuTu'], errors='coerce'),
            'product_code': ctd_clean['MaHangHoa'],
            'product_name': ctd_clean['MaHangHoa'].map(sp_name_map),
            'unit': ctd_clean['DonViTinh'],
            'qty': sl,
            'factor': sl_quy_doi / sl,
            'qty_base': sl_quy_doi,
            'unit_price': pd.to_numeric(ctd_clean['GiaDonVi'], errors='coerce'),
            'line_discount': pd.to_numeric(ctd_clean['ChietKhau'], errors='coerce'),
            'amount': pd.to_numeric(ctd_clean['TriGia'], errors='coerce'),
            'cost_unit': pd.to_numeric(ctd_clean['GiaVonLucBan'], errors='coerce'),
            'is_fee': False,
            'is_topping': False
        })
        lines_df['factor'] = lines_df['factor'].fillna(1.0)

    # 8. Thanh toán (payments)
    df_tt = raw.get('pos.sqlite::thanh_toan', pd.DataFrame())
    payments_df = pd.DataFrame()
    if not df_tt.empty:
        pay_map = {'cash': 'tiền mặt', 'transfer': 'chuyển khoản', 'ewallet': 'ví điện tử', 'cod': 'cod'}
        payments_df = pd.DataFrame({
            'order_id': df_tt['MaHoaDon'],
            'pay_time': pd.to_datetime(df_tt['NgayGioThu'], errors='coerce'),
            'amount': pd.to_numeric(df_tt['SoTienThu'], errors='coerce'),
            'method': df_tt['PhuongThuc'].map(pay_map).fillna('khác')
        })

    # 9. Trả hàng (returns)
    df_th = raw.get('pos.sqlite::tra_hang', pd.DataFrame())
    returns_df = pd.DataFrame()
    if not df_th.empty:
        returns_df = pd.DataFrame({
            'order_id': df_th['MaHoaDon'],
            'return_time': pd.to_datetime(df_th['NgayGioTra'], errors='coerce'),
            'amount': pd.to_numeric(df_th['TienHoanTra'], errors='coerce'),
            'reason': df_th['NguyenNhan']
        })

    # 10. Nhập hàng (purchases)
    df_pn = raw.get('pos.sqlite::phieu_nhap', pd.DataFrame())
    df_ctn = raw.get('pos.sqlite::chi_tiet_nhap', pd.DataFrame())
    purchases_df = pd.DataFrame()
    if not df_pn.empty and not df_ctn.empty:
        merged_pn = pd.merge(df_ctn, df_pn[['MaPhieuNhap', 'NgayNhapKho', 'MaNhaCungCap']], on='MaPhieuNhap', how='left')
        ncc_name_map = df_ncc.set_index('MaNhaCungCap')['TenGoi'].to_dict() if not df_ncc.empty else {}
        sp_name_map = df_sp.set_index('MaHangHoa')['TenGoi'].to_dict() if not df_sp.empty else {}
        
        sl_nhap = pd.to_numeric(merged_pn['SL'], errors='coerce')
        don_gia_nhap = pd.to_numeric(merged_pn['DonGiaNhap'], errors='coerce')

        purchases_df = pd.DataFrame({
            'receipt_id': merged_pn['MaPhieuNhap'],
            'receipt_date': pd.to_datetime(merged_pn['NgayNhapKho'], errors='coerce'),
            'supplier': merged_pn['MaNhaCungCap'].map(ncc_name_map),
            'product_code': merged_pn['MaHangHoa'],
            'product_name': merged_pn['MaHangHoa'].map(sp_name_map),
            'unit': merged_pn['DonViTinh'],
            'qty': sl_nhap,
            'unit_cost': don_gia_nhap,
            'amount': sl_nhap * don_gia_nhap,
            'cancelled': False,
            'lot_id': merged_pn['MaLo'],
            'expiry': pd.to_datetime(merged_pn['HanSuDung'], errors='coerce')
        })

    # 11. Thẻ kho (stock_moves)
    df_tk = raw.get('pos.sqlite::the_kho', pd.DataFrame())
    stock_moves_df = pd.DataFrame()
    if not df_tk.empty:
        stock_moves_df = pd.DataFrame({
            'product_code': df_tk['MaHangHoa'],
            'time': pd.to_datetime(df_tk['NgayGioPhatSinh'], errors='coerce'),
            'qty_base': pd.to_numeric(df_tk['SLQuyDoi'], errors='coerce'),
            'kind': df_tk['LoaiGiaoDich'],
            'doc_id': df_tk['MaChungTu'],
            'balance': pd.to_numeric(df_tk['TonCuoi'], errors='coerce')
        })

    # 12. Lịch sử giá (price_history)
    df_lsg = raw.get('pos.sqlite::lich_su_gia', pd.DataFrame())
    price_history_df = pd.DataFrame()
    if not df_lsg.empty:
        sp_name_map = df_sp.set_index('MaHangHoa')['TenGoi'].to_dict() if not df_sp.empty else {}
        price_history_df = pd.DataFrame({
            'product_code': df_lsg['MaHangHoa'],
            'product_name': df_lsg['MaHangHoa'].map(sp_name_map),
            'start_date': pd.to_datetime(df_lsg['NgayApDung'], errors='coerce'),
            'price': pd.to_numeric(df_lsg['GiaBanLe'], errors='coerce')
        })

    # 13. Lô hàng (lots)
    df_lo = raw.get('pos.sqlite::lo_hang', pd.DataFrame())
    lots_df = pd.DataFrame()
    if not df_lo.empty:
        sp_name_map = df_sp.set_index('MaHangHoa')['TenGoi'].to_dict() if not df_sp.empty else {}
        lots_df = pd.DataFrame({
            'lot_id': df_lo['MaLo'],
            'product_code': df_lo['MaHangHoa'],
            'product_name': df_lo['MaHangHoa'].map(sp_name_map),
            'receipt_id': df_lo['MaPhieuNhap'],
            'expiry': pd.to_datetime(df_lo['HanSuDung'], errors='coerce'),
            'qty_base_in': pd.to_numeric(df_lo['SLNhapQuyDoi'], errors='coerce'),
            'unit_cost_base': pd.to_numeric(df_lo['DonGiaNhap'], errors='coerce')
        })

    return {
        'orders': orders_df,
        'lines': lines_df,
        'products': products_df,
        'units': units_df,
        'customers': customers_df,
        'payments': payments_df,
        'purchases': purchases_df,
        'returns': returns_df,
        'stock_moves': stock_moves_df,
        'price_history': price_history_df,
        'lots': lots_df,
        'staff': staff_df,
        'suppliers': suppliers_df
    }
