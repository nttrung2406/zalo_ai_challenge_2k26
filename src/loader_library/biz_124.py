import pandas as pd
import numpy as np
import re
from datetime import datetime

NOTES = """
Business biz_124 is a pharmacy / retail store.
Data Coverage:
- Orders and sales details range from 2025-01-01 to 2026-05-17.
- Purchase orders range from 2025-01-01 to 2026-05-25.
- Expense records, price history, and stock snapshot are available.

Key Data Mappings & Assumptions:
- `orders`: Built from `BanHang_HoaDon.xlsx`. Status is mapped explicitly from the raw column 'Trạng thái':
  - 'Đã giao' -> 'hoàn thành'
  - 'Đổi trả' -> 'trả hàng'
  - 'Không giao được' -> 'huỷ'
  - 'Đang vận chuyển' -> 'đang giao'
  Payments are covered by the `payments` table (`BanHang_PhieuThu.xlsx`), so `paid_at_purchase` is not filled here.
- `lines`: Built from `BanHang_ChiTietHoaDon.xlsx`. Export duplicates within orders are dropped.
- `products`: Built from `BanHang_HangHoa.xlsx`.
- `units`: Unit conversion factors from `BanHang_DonViQuyDoi.xlsx`.
- `customers`: Built from `BanHang_KhachHang.xlsx`. Customer group comes from the 'Hạng' column.
- `payments`: Built from `BanHang_PhieuThu.xlsx`.
- `purchases`: Built from `SoTay_NhapHang.xlsx`.
- `price_history`: Built from `BanHang_LichSuGia.xlsx`.
- `lots`: Built from `BanHang_LoHang.xlsx`.
- `lot_sales`: Built from `BanHang_BanTheoLo.xlsx`.
- `expenses`: Built from `SoTay_ChiPhi.xlsx`.
- `stock`: Built from `ton_kho.csv`.
- `staff`: Staff is derived from order salespersons ('Mã NV bán' mapped to staff table).
"""

def load(raw: dict) -> dict[str, pd.DataFrame]:
    # 1. Products & Units
    df_hang = table(raw, 'BanHang_HangHoa.xlsx::Sheet1', 0)
    products = pd.DataFrame({
        'product_code': df_hang['ma_sp'].astype(str).str.strip(),
        'product_name': df_hang['Món'].astype(str).str.strip(),
        'group': df_hang['Phân loại'].astype(str).str.strip(),
        'base_unit': df_hang['Đơn vị'].astype(str).str.strip(),
        'cost_base': number_series(df_hang['Giá vốn hiện tại']),
        'price': number_series(df_hang['Giá']),
        'is_goods': True,
        'active': True
    })

    df_thuoc = table(raw, 'BanHang_Thuoc.xlsx::Sheet1', 0)
    df_thuoc_clean = pd.DataFrame({
        'product_code': df_thuoc['Mã HH'].astype(str).str.strip(),
        'active_ingredient': df_thuoc['Hoạt chất'].astype(str).str.strip(),
        'is_rx': df_thuoc['Kê đơn'].astype(str).str.lower().isin(['true', '1'])
    })
    products = products.merge(df_thuoc_clean, on='product_code', how='left')
    products['is_rx'] = products['is_rx'].fillna(False)

    df_quy_doi = table(raw, 'BanHang_DonViQuyDoi.xlsx::Sheet1', 0)
    units = pd.DataFrame({
        'product_code': df_quy_doi['Mã sp'].astype(str).str.strip(),
        'product_name': products.set_index('product_code')['product_name'].reindex(df_quy_doi['Mã sp']).values,
        'unit': df_quy_doi['Đơn vị'].astype(str).str.strip(),
        'factor': number_series(df_quy_doi['Bằng']),
        'price': number_series(df_quy_doi['Giá bán theo đơn vị quy đổi'])
    })

    # 2. Customers
    df_kh = table(raw, 'BanHang_KhachHang.xlsx::Sheet1', 0)
    customers = pd.DataFrame({
        'customer_id': df_kh['Customer ID'].astype(str).str.strip(),
        'customer_name': df_kh['ten_kh'].astype(str).str.strip(),
        'phone': df_kh['Số điện thoại'].astype(str).str.strip(),
        'group': df_kh['Hạng'].astype(str).str.strip(),
        'register_date': pd.NaT,
        'gender': None,
        'address': None
    })

    # 3. Orders
    df_hd = table(raw, 'BanHang_HoaDon.xlsx::Sheet1', 0)
    
    status_map = {
        'Đã giao': 'hoàn thành',
        'Đổi trả': 'trả hàng',
        'Không giao được': 'huỷ',
        'Đang vận chuyển': 'đang giao'
    }
    
    pay_map = {
        'Tiền mặt': 'tiền mặt',
        'Chuyển khoản': 'chuyển khoản',
        'Ví điện tử': 'ví điện tử',
        'Thu hộ (COD)': 'cod',
        'Ghi nợ': 'ghi nợ'
    }

    orders = pd.DataFrame({
        'order_id': df_hd['Order ID'].astype(str).str.strip(),
        'order_date': date_series(df_hd['Ngày bán']),
        'order_time': pd.to_datetime(df_hd['Giờ tạo đơn'], errors='coerce'),
        'status': df_hd['Trạng thái'].map(status_map).fillna('hoàn thành'),
        'customer_id': df_hd['Mã KH mua'].astype(str).str.strip().replace({'nan': None, 'None': None}),
        'customer_name': df_hd['Tên KH'].astype(str).str.strip(),
        'staff': df_hd['Mã NV bán'].astype(str).str.strip(),
        'channel': df_hd['Nguồn đơn'].astype(str).str.strip(),
        'payment_method': df_hd['Phương thức TT'].map(pay_map).fillna('khác'),
        'payment_raw': df_hd['Phương thức TT'].astype(str).str.strip(),
        'goods_total': money_series(df_hd['Tiền hàng trước giảm']),
        'order_discount': money_series(df_hd['CK']),
        'total_payable': money_series(df_hd['Tong tien']),
        'branch': None,
        'note': None
    })
    orders['customer_id'] = orders['customer_id'].where(orders['customer_id'].notna(), None)

    # 4. Lines
    df_ct = table(raw, 'BanHang_ChiTietHoaDon.xlsx::Sheet1', 0)
    df_ct = df_ct.drop_duplicates(subset=['Mã giao dịch', 'Ma hang', 'Slg', 'Thanh tien'])

    # Map factors
    unit_factor_map = units.set_index(['product_code', 'unit'])['factor'].to_dict()
    
    def get_factor(row):
        code = str(row['Ma hang']).strip()
        u = str(row['Đ.vị']).strip()
        return unit_factor_map.get((code, u), 1.0)

    factors = df_ct.apply(get_factor, axis=1)
    slg = number_series(df_ct['Slg'])
    
    lines = pd.DataFrame({
        'order_id': df_ct['Mã giao dịch'].astype(str).str.strip(),
        'line_no': number_series(df_ct['TT dòng']),
        'product_code': df_ct['Ma hang'].astype(str).str.strip(),
        'product_name': df_ct['Chi tiết hàng'].astype(str).str.strip(),
        'unit': df_ct['Đ.vị'].astype(str).str.strip(),
        'qty': slg,
        'factor': factors,
        'qty_base': slg * factors,
        'unit_price': money_series(df_ct['Giá niêm yết']),
        'line_discount': money_series(df_ct['Khuyến mãi']),
        'amount': money_series(df_ct['Thanh tien']),
        'cost_unit': money_series(df_ct['Giá vốn lúc bán']),
        'is_fee': False,
        'is_topping': False
    })

    # 5. Payments
    df_pt = table(raw, 'BanHang_PhieuThu.xlsx::Sheet1', 0)
    payments = pd.DataFrame({
        'order_id': df_pt['Mã bill'].astype(str).str.strip(),
        'pay_time': pd.to_datetime(df_pt['Thời gian thu'], errors='coerce'),
        'amount': money_series(df_pt['Số tiền thu']),
        'method': df_pt['PTTT'].map(pay_map).fillna('khác'),
        'note': None
    })

    # 6. Purchases
    df_pn = table(raw, 'SoTay_NhapHang.xlsx::Sheet1', 2)
    purchases = pd.DataFrame({
        'receipt_id': df_pn['Số phiếu'].astype(str).str.strip(),
        'receipt_date': date_series(df_pn['Ngày nhập']),
        'supplier': df_pn['Nhà cung cấp'].astype(str).str.strip(),
        'product_code': df_pn['Product'].map(products.set_index('product_name')['product_code']).fillna(df_pn['Product']).astype(str).str.strip(),
        'product_name': df_pn['Product'].astype(str).str.strip(),
        'unit': df_pn['ĐVT nhập'].astype(str).str.strip(),
        'qty': number_series(df_pn['SL nhập']),
        'unit_cost': money_series(df_pn['Giá nhập']),
        'amount': money_series(df_pn['Thành tiền']),
        'cancelled': False,
        'lot_id': df_pn['Lô'].astype(str).str.strip(),
        'expiry': pd.to_datetime(df_pn['HSD'], errors='coerce')
    })
    
    purch_factors = purchases.apply(lambda r: unit_factor_map.get((r['product_code'], r['unit']), 1.0), axis=1)
    purchases['factor'] = purch_factors
    purchases['qty_base'] = purchases['qty'] * purchases['factor']

    # 7. Lots
    df_lo = table(raw, 'BanHang_LoHang.xlsx::Sheet1', 0)
    lots = pd.DataFrame({
        'lot_id': df_lo['Lô'].astype(str).str.strip(),
        'product_code': df_lo['Mã món'].astype(str).str.strip(),
        'product_name': products.set_index('product_code')['product_name'].reindex(df_lo['Mã món']).values,
        'receipt_id': df_lo['Mã phiếu nhập'].astype(str).str.strip(),
        'receipt_date': pd.NaT,
        'expiry': pd.to_datetime(df_lo['HSD'], errors='coerce'),
        'qty_base_in': number_series(df_lo['SL nhập (ĐVT cơ bản)']),
        'unit_cost_base': np.nan
    })

    # 8. Lot Sales
    df_btl = table(raw, 'BanHang_BanTheoLo.xlsx::Sheet1', 0)
    lot_sales = pd.DataFrame({
        'order_id': df_btl['Mã hóa đơn'].astype(str).str.strip(),
        'line_no': number_series(df_btl['No.']),
        'lot_id': df_btl['Lô'].astype(str).str.strip(),
        'qty_base': number_series(df_btl['SL quy ra lẻ']),
        'qty_base_returned': number_series(df_btl['SL trả (ĐVT cơ bản)'])
    })

    # 9. Price History
    df_lsu = table(raw, 'BanHang_LichSuGia.xlsx::Sheet1', 0)
    price_history = pd.DataFrame({
        'product_code': df_lsu['Mã sản phẩm'].astype(str).str.strip(),
        'product_name': df_lsu['Sản phẩm'].astype(str).str.strip(),
        'start_date': pd.to_datetime(df_lsu['Ngày áp dụng'], errors='coerce'),
        'price': number_series(df_lsu['Giá mới']),
        'unit': None
    })

    # 10. Expenses
    df_cp = table(raw, 'SoTay_ChiPhi.xlsx::Sheet1', 2)
    expenses = pd.DataFrame({
        'date': date_series(df_cp['Ngày chi']),
        'category': df_cp['Mục'].astype(str).str.strip(),
        'amount': money_series(df_cp['So tien']),
        'note': None
    })

    # 11. Stock Snapshot
    df_tk = table(raw, 'ton_kho.csv', 0) if isinstance(raw.get('ton_kho.csv'), pd.DataFrame) else table({**raw, 'ton_kho.csv': pd.read_csv(raw['ton_kho.csv']) if isinstance(raw['ton_kho.csv'], str) else raw['ton_kho.csv']}, 'ton_kho.csv', 0)
    stock = pd.DataFrame({
        'product_code': df_tk['ID SP'].astype(str).str.strip(),
        'product_name': df_tk['Hàng hóa'].astype(str).str.strip(),
        'qty_base': number_series(df_tk['Ton kho']),
        'as_of': pd.to_datetime('2026-05-25'),
        'unit': df_tk['Đơn vị'].astype(str).str.strip()
    })

    # Staff table derived from orders
    staff_names = orders['staff'].dropna().unique()
    staff = pd.DataFrame({
        'staff_id': staff_names,
        'staff_name': staff_names,
        'aliases': [[] for _ in staff_names]
    })

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'customers': customers,
        'payments': payments,
        'purchases': purchases,
        'lots': lots,
        'lot_sales': lot_sales,
        'price_history': price_history,
        'expenses': expenses,
        'stock': stock,
        'staff': staff
    }
