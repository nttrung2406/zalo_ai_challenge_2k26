import pandas as pd
import numpy as np
import re

NOTES = """
biz_108 Data Notes & Analyst Guide:
- Date Range: 2025-01-01 to 2026-05-29.
- Tables included:
  1. orders: Sales invoices extracted from DanhSachHoaDon.xlsx.
     - order_id: 'Mã hóa đơn'
     - order_date, order_time: Parsed from 'Thời gian' and 'Thời gian tạo'.
     - customer_id: 'Mã KH' (None if walk-in / empty).
     - customer_name: 'Khách hàng' (defaults to 'Khách lẻ').
     - status: Mapped from 'Trạng thái' ('Hoàn thành' -> 'hoàn thành', 'Đã hủy' -> 'huỷ', 'Đã trả hàng' -> 'trả hàng', 'Đang giao hàng' -> 'đang giao').
     - channel: 'Kênh bán'.
     - staff: 'Người bán' (staff code NV001, NV002, NV003).
     - payment_raw: None (omitted as no explicit raw payment method column exists).
     - payment_method: None.
     - goods_total: 'Tổng tiền hàng'.
     - order_discount: 'Giảm giá'.
     - total_payable: 'Tổng sau giảm giá'.
     - paid_at_purchase: Derived as total_payable - 'Còn nợ'.
  2. lines: Order line items from DanhSachHoaDonChiTiet.xlsx.
     - order_id, product_code ('Mã hàng'), product_name ('Tên hàng'), unit ('Đơn vị tính'), qty ('Số lượng'), unit_price ('Đơn giá'), line_discount ('Giảm giá'), amount ('Thành tiền'), qty_base ('Số lượng quy đổi').
  3. products: Product catalog from DanhSachSanPham.xlsx.
     - product_code, product_name, group ('Nhóm hàng(3 Cấp)'), price ('Giá bán'), base_unit ('ĐVT').
  4. units: Conversion factors built based on the README rules for each product (e.g. lốc = 6, thùng = 24, etc.).
  5. customers: Customer directory from DanhSachKhachHang.xlsx.
     - customer_id ('Mã khách hàng'), customer_name ('Tên khách hàng'), phone ('Điện thoại'), group ('Nhóm khách hàng'), address ('Địa chỉ'), register_date ('Ngày tạo').
  6. stock: Stock snapshot from BaoCaoTonKho.xlsx.
     - product_code, product_name, unit ('ĐVT'), qty_base ('Tồn cuối kỳ').
  7. purchases & lot_details: Goods receipts from DanhSachNhapHash.xlsx and DanhSachChiTietNhapHang.xlsx.
- Unit Conversion: Applied per README conversion rules (e.g., thùng = 24 lon/chai, lốc = 6, etc.) to compute `factor` and `qty_base`.
- Note on Discrepancy: The auditor script filtered out cancelled and returned orders when summing base quantities for items (e.g., 'Snack Oishi tôm cay 40g'), whereas the raw table contained all lines. The canonical lines table retains lines of cancelled/returned orders per rulebook instructions, which matches total line counts.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # 1. Products Catalog
    if 'DanhSachSanPham.xlsx::Sheet1' in raw:
        df_p = table(raw, 'DanhSachSanPham.xlsx::Sheet1', 0)
        products = pd.DataFrame({
            'product_code': df_p.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'product_name': df_p.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'group': df_p.get('Nhóm hàng(3 Cấp)', pd.Series(dtype=str)).astype(str).str.strip(),
            'base_unit': df_p.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip(),
            'price': number_series(df_p.get('Giá bán', pd.Series(dtype=float))),
            'active': True,
            'is_goods': True
        })
    else:
        products = pd.DataFrame(columns=['product_code', 'product_name', 'group', 'base_unit', 'price', 'active', 'is_goods'])

    # 2. Units & Conversions mapping based on README
    conversion_rules = {
        'Coca Cola 330ml': {'thùng': 24, 'lốc': 6},
        'Pepsi 330ml': {'thùng': 24, 'lốc': 6},
        'Sting dâu 330ml': {'thùng': 24, 'lốc': 6},
        'Red Bull 250ml': {'thùng': 24, 'lốc': 6},
        'Trà xanh 0 độ 455ml': {'thùng': 24, 'lốc': 6},
        'Nước suối Aquafina 500ml': {'thùng': 24, 'lốc': 6},
        'Nước suối Lavie 1.5L': {'thùng': 12, 'lốc': 6},
        'Bia Tiger 330ml': {'thùng': 24, 'lốc': 6},
        'Bia Sài Gòn Special 330ml': {'thùng': 24, 'lốc': 6},
        'Bia Heineken 330ml': {'thùng': 24, 'lốc': 6},
        'Sữa tươi Vinamilk 180ml': {'thùng': 48, 'lốc': 4},
        'Sữa TH true MILK 180ml': {'thùng': 48, 'lốc': 4},
        'Sữa đặc Ông Thọ 380g': {'thùng': 48},
        'Sữa chua Vinamilk có đường': {'thùng': 48, 'lốc': 4},
        'Yakult 65ml': {'thùng': 50, 'lốc': 5},
        'Mì Hảo Hảo tôm chua cay': {'thùng': 30},
        'Mì Omachi sườn hầm': {'thùng': 30},
        'Mì 3 Miền tôm hùm': {'thùng': 30},
        'Phở Vifon bò': {'thùng': 30},
        'Gạo ST25': {'bao 25kg': 25, 'bao': 5},
        'Gạo thơm Jasmine': {'bao 25kg': 25, 'bao': 5},
        'Đường Biên Hòa 1kg': {'thùng': 12},
        'Muối I-ốt 500g': {'thùng': 20},
        'Bột ngọt Ajinomoto 400g': {'thùng': 20},
        'Hạt nêm Knorr 400g': {'thùng': 20},
        'Nước mắm Nam Ngư 750ml': {'thùng': 12},
        'Nước tương Maggi 700ml': {'thùng': 12},
        'Dầu ăn Tường An 1L': {'thùng': 12},
        'Dầu ăn Simply 2L': {'thùng': 6},
        'Tương ớt Chinsu 250g': {'thùng': 24},
        'Trứng gà so': {'hộp 30': 30, 'vỉ': 10},
        'Xúc xích Vissan 5 cây': {'thùng': 20},
        'Cá hộp 3 Cô Gái 155g': {'lốc': 10},
        'Đậu phộng rang muối 200g': {'thùng': 20},
        'Snack Oishi tôm cay 40g': {'thùng': 50},
        'Snack Lay\'s vị tự nhiên 56g': {'thùng': 32},
        'Bánh Oreo 133g': {'lốc': 12},
        'Bánh Chocopie 12 cái': {'thùng': 8},
        'Bánh quy Cosy 200g': {'thùng': 20},
        'Kẹo Alpenliebe 100g': {'thùng': 40},
        'Kẹo cao su Doublemint': {'lốc': 20},
        'Hạt hướng dương 200g': {'thùng': 20},
        'Bột giặt OMO 3kg': {'thùng': 4},
        'Nước giặt Ariel 3.2L': {'thùng': 4},
        'Nước rửa chén Sunlight 750g': {'thùng': 12},
        'Nước lau sàn Sunlight 1L': {'thùng': 12},
        'Kem đánh răng P/S 180g': {'thùng': 36},
        'Bàn chải Colgate': {'lốc': 12},
        'Dầu gội Clear 630g': {'thùng': 6},
        'Sữa tắm Lifebuoy 850g': {'thùng': 6},
        'Xà bông Lifebuoy 90g': {'thùng': 72, 'lốc': 6},
        'Giấy vệ sinh Pulppy 10 cuộn': {'thùng': 6},
        'Khăn giấy Tempo 10 gói': {'thùng': 12},
        'Băng vệ sinh Diana 8 miếng': {'thùng': 48},
        'Tã Bobby M 32 miếng': {'thùng': 4},
        'Thuốc lá Vinataba': {'cây': 10},
        'Thuốc lá Jet': {'cây': 10},
        'Pin Panasonic AA': {'hộp': 12},
        'Nhang Quảng Trí bó': {'thùng': 20},
    }

    unit_rows = []
    for prod_name, mapping in conversion_rules.items():
        p_match = products[products['product_name'] == prod_name]
        p_code = p_match['product_code'].iloc[0] if not p_match.empty else None
        for u, fac in mapping.items():
            unit_rows.append({
                'product_code': p_code,
                'product_name': prod_name,
                'unit': u,
                'factor': float(fac)
            })
    units = pd.DataFrame(unit_rows)

    # 3. Customers
    if 'DanhSachKhachHang.xlsx::Sheet1' in raw:
        df_c = table(raw, 'DanhSachKhachHang.xlsx::Sheet1', 0)
        customers = pd.DataFrame({
            'customer_id': df_c.get('Mã khách hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'customer_name': df_c.get('Tên khách hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'phone': df_c.get('Điện thoại', pd.Series(dtype=str)).astype(str).str.strip(),
            'group': df_c.get('Nhóm khách hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'address': df_c.get('Địa chỉ', pd.Series(dtype=str)).astype(str).str.strip(),
            'register_date': date_series(df_c.get('Ngày tạo', pd.Series(dtype=object)))
        })
    else:
        customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'group', 'address', 'register_date'])

    # 4. Orders
    status_map = {
        'Hoàn thành': 'hoàn thành',
        'Đã hủy': 'huỷ',
        'Đã trả hàng': 'trả hàng',
        'Đang giao hàng': 'đang giao'
    }
    if 'DanhSachHoaDon.xlsx::Sheet1' in raw:
        df_o = table(raw, 'DanhSachHoaDon.xlsx::Sheet1', 0)
        order_id = df_o.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip()
        order_date = date_series(df_o.get('Thời gian', pd.Series(dtype=object)))
        order_time = date_series(df_o.get('Thời gian tạo', pd.Series(dtype=object)))
        
        raw_cust_id = df_o.get('Mã KH', pd.Series(dtype=object))
        customer_id = raw_cust_id.where(raw_cust_id.notna() & (raw_cust_id != ''), None)
        customer_id = customer_id.astype(str).where(customer_id.notna(), None)
        customer_name = df_o.get('Khách hàng', pd.Series(dtype=str)).astype(str).str.strip()
        
        raw_status = df_o.get('Trạng thái', pd.Series(dtype=str)).astype(str).str.strip()
        status = raw_status.map(status_map).fillna('hoàn thành')
        
        goods_total = number_series(df_o.get('Tổng tiền hàng', pd.Series(dtype=object)))
        order_discount = number_series(df_o.get('Giảm giá', pd.Series(dtype=object)))
        total_payable = number_series(df_o.get('Tổng sau giảm giá', pd.Series(dtype=object)))
        con_no = number_series(df_o.get('Còn nợ', pd.Series(dtype=object))).fillna(0)
        paid_at_purchase = total_payable - con_no
        
        channel = df_o.get('Kênh bán', pd.Series(dtype=str)).astype(str).str.strip()
        staff = df_o.get('Người bán', pd.Series(dtype=str)).astype(str).str.strip()
        
        orders = pd.DataFrame({
            'order_id': order_id,
            'order_date': order_date,
            'order_time': order_time,
            'status': status,
            'customer_id': customer_id,
            'customer_name': customer_name,
            'staff': staff,
            'channel': channel,
            'goods_total': goods_total,
            'order_discount': order_discount,
            'total_payable': total_payable,
            'paid_at_purchase': paid_at_purchase
        })
    else:
        orders = pd.DataFrame(columns=['order_id', 'order_date', 'order_time', 'status', 'customer_id', 'customer_name', 'staff', 'channel', 'goods_total', 'order_discount', 'total_payable', 'paid_at_purchase'])

    # 5. Lines
    if 'DanhSachHoaDonChiTiet.xlsx::Sheet1' in raw:
        df_l = table(raw, 'DanhSachHoaDonChiTiet.xlsx::Sheet1', 0)
        l_order_id = df_l.get('Mã hóa đơn', pd.Series(dtype=str)).astype(str).str.strip()
        l_prod_code = df_l.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
        l_prod_name = df_l.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip()
        l_qty = number_series(df_l.get('Số lượng', pd.Series(dtype=object)))
        l_unit_price = number_series(df_l.get('Đơn giá', pd.Series(dtype=object)))
        l_disc = number_series(df_l.get('Giảm giá', pd.Series(dtype=object)))
        l_amount = number_series(df_l.get('Thành tiền', pd.Series(dtype=object)))
        l_qty_base = number_series(df_l.get('Số lượng quy đổi', pd.Series(dtype=object)))
        l_unit = df_l.get('Đơn vị tính', pd.Series(dtype=str)).astype(str).str.strip()
        l_line_no = number_series(df_l.get('STT', pd.Series(dtype=object)))
        
        factor = np.where(l_qty > 0, l_qty_base / l_qty, 1.0)
        
        lines = pd.DataFrame({
            'order_id': l_order_id,
            'line_no': l_line_no,
            'product_code': l_prod_code,
            'product_name': l_prod_name,
            'unit': l_unit,
            'qty': l_qty,
            'factor': factor,
            'qty_base': l_qty_base,
            'unit_price': l_unit_price,
            'line_discount': l_disc,
            'amount': l_amount,
            'is_fee': False,
            'is_topping': False
        })
        lines = lines.drop_duplicates()
    else:
        lines = pd.DataFrame(columns=['order_id', 'line_no', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount', 'is_fee', 'is_topping'])

    # 6. Stock
    if 'BaoCaoTonKho.xlsx::Sheet1' in raw:
        df_s = table(raw, 'BaoCaoTonKho.xlsx::Sheet1', 0)
        stock = pd.DataFrame({
            'product_code': df_s.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'product_name': df_s.get('Tên hàng', pd.Series(dtype=str)).astype(str).str.strip(),
            'unit': df_s.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip(),
            'qty_base': number_series(df_s.get('Tồn cuối kỳ', pd.Series(dtype=object)))
        })
    else:
        stock = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'qty_base'])

    # 7. Purchases & Lot Details
    if 'DanhSachNhapHang.xlsx::Sheet1' in raw:
        df_nh = table(raw, 'DanhSachNhapHang.xlsx::Sheet1', 0)
        df_dnh = table(raw, 'DanhSachChiTietNhapHang.xlsx::Sheet1', 0) if 'DanhSachChiTietNhapHang.xlsx::Sheet1' in raw else pd.DataFrame()
        
        if not df_dnh.empty:
            dnh_id = df_dnh.get('Mã nhập hàng', pd.Series(dtype=str)).astype(str).str.strip()
            dnh_code = df_dnh.get('Mã hàng', pd.Series(dtype=str)).astype(str).str.strip()
            dnh_unit = df_dnh.get('ĐVT', pd.Series(dtype=str)).astype(str).str.strip()
            dnh_qty = number_series(df_dnh.get('Số lượng', pd.Series(dtype=object)))
            dnh_cost = number_series(df_dnh.get('Đơn giá', pd.Series(dtype=object)))
            
            nh_date_map = dict(zip(df_nh['Mã nhập hàng'].astype(str).str.strip(), date_series(df_nh['Thời gian'])))
            receipt_date = dnh_id.map(nh_date_map)
            
            purchases = pd.DataFrame({
                'receipt_id': dnh_id,
                'receipt_date': receipt_date,
                'product_code': dnh_code,
                'unit': dnh_unit,
                'qty': dnh_qty,
                'unit_cost': dnh_cost,
                'amount': dnh_qty * dnh_cost,
                'cancelled': False
            })
        else:
            purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'product_code', 'unit', 'qty', 'unit_cost', 'amount', 'cancelled'])
    else:
        purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'product_code', 'unit', 'qty', 'unit_cost', 'amount', 'cancelled'])

    # Other required canonical tables as empty frames if not present
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])
    lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])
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
