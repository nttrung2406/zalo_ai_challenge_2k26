import pandas as pd
import numpy as np
import re

NOTES = """
Business biz_107: Sổ bán hàng chủ tiệm tự ghi trên Excel (SoBanHang.xlsx).
- Dữ liệu bao gồm các dòng bán hàng từ 01/03/2025 đến 22/07/2026.
- Do file không có mã đơn hàng riêng, mỗi dòng được xem là một đơn hàng riêng biệt (order_id = 'SoBanHang_r_{index}').
- Trạng thái xử lý được chuẩn hóa sang các giá trị: 'hoàn thành', 'huỷ', 'trả hàng', 'đang giao' dựa trên các nhãn nguồn:
  + 'Đã hoàn thành' -> 'hoàn thành'
  + 'trả hàng' -> 'trả hàng'
  + 'Không giao được' -> 'huỷ'
  + 'đang gửi' -> 'đang giao'
- Đã loại bỏ các dòng tổng hợp (summary rows như 'Tổng ngày...').
- Các biến thể chính tả tên sản phẩm đã được chuẩn hóa (như 'Thuốc lá Jet', 'Kẹo Alpenliebe 100g', 'Băng vệ sinh Diana 8 miếng').
"""

def load(raw) -> dict[str, pd.DataFrame]:
    conversion_map = {
        'Coca Cola 330ml': {'lốc': 6, 'thùng': 24, 'base': 'lon'},
        'Pepsi 330ml': {'lốc': 6, 'thùng': 24, 'base': 'lon'},
        'Sting dâu 330ml': {'lốc': 6, 'thùng': 24, 'base': 'chai'},
        'Red Bull 250ml': {'lốc': 6, 'thùng': 24, 'base': 'lon'},
        'Trà xanh 0 độ 455ml': {'lốc': 6, 'thùng': 24, 'base': 'chai'},
        'Nước suối Aquafina 500ml': {'lốc': 6, 'thùng': 24, 'base': 'chai'},
        'Nước suối Lavie 1.5L': {'lốc': 6, 'thùng': 12, 'base': 'chai'},
        'Bia Tiger 330ml': {'lốc': 6, 'thùng': 24, 'base': 'lon'},
        'Bia Sài Gòn Special 330ml': {'lốc': 6, 'thùng': 24, 'base': 'lon'},
        'Bia Heineken 330ml': {'lốc': 6, 'thùng': 24, 'base': 'lon'},
        'Sữa tươi Vinamilk 180ml': {'lốc': 4, 'thùng': 48, 'base': 'hộp'},
        'Sữa TH true MILK 180ml': {'lốc': 4, 'thùng': 48, 'base': 'hộp'},
        'Sữa đặc Ông Thọ 380g': {'thùng': 48, 'base': 'hộp'},
        'Sữa chua Vinamilk có đường': {'lốc': 4, 'thùng': 48, 'base': 'hộp'},
        'Yakult 65ml': {'lốc': 5, 'thùng': 50, 'base': 'chai'},
        'Mì Hảo Hảo tôm chua cay': {'thùng': 30, 'base': 'gói'},
        'Mì Omachi sườn hầm': {'thùng': 30, 'base': 'gói'},
        'Mì 3 Miền tôm hùm': {'thùng': 30, 'base': 'gói'},
        'Phở Vifon bò': {'thùng': 30, 'base': 'gói'},
        'Gạo ST25': {'bao': 5, 'bao 25kg': 25, 'base': 'kg'},
        'Gạo thơm Jasmine': {'bao': 5, 'bao 25kg': 25, 'base': 'kg'},
        'Đường Biên Hòa 1kg': {'thùng': 12, 'base': 'gói'},
        'Muối I-ốt 500g': {'thùng': 20, 'base': 'gói'},
        'Bột ngọt Ajinomoto 400g': {'thùng': 20, 'base': 'gói'},
        'Hạt nêm Knorr 400g': {'thùng': 20, 'base': 'gói'},
        'Nước mắm Nam Ngư 750ml': {'thùng': 12, 'base': 'chai'},
        'Nước tương Maggi 700ml': {'thùng': 12, 'base': 'chai'},
        'Dầu ăn Tường An 1L': {'thùng': 12, 'base': 'chai'},
        'Dầu ăn Simply 2L': {'thùng': 6, 'base': 'chai'},
        'Tương ớt Chinsu 250g': {'thùng': 24, 'base': 'chai'},
        'Trứng gà so': {'vỉ': 10, 'hộp 30': 30, 'base': 'quả'},
        'Xúc xích Vissan 5 cây': {'thùng': 20, 'base': 'gói'},
        'Cá hộp 3 Cô Gái 155g': {'lốc': 10, 'base': 'hộp'},
        'Đậu phộng rang muối 200g': {'thùng': 20, 'base': 'gói'},
        'Snack Oishi tôm cay 40g': {'thùng': 50, 'base': 'gói'},
        'Snack Lay\'s vị tự nhiên 56g': {'thùng': 32, 'base': 'gói'},
        'Bánh Oreo 133g': {'lốc': 12, 'base': 'gói'},
        'Bánh Chocopie 12 cái': {'thùng': 8, 'base': 'hộp'},
        'Bánh quy Cosy 200g': {'thùng': 20, 'base': 'gói'},
        'Kẹo Alpenliebe 100g': {'thùng': 40, 'base': 'gói'},
        'Kẹo cao su Doublemint': {'lốc': 20, 'base': 'vỉ'},
        'Hạt hướng dương 200g': {'thùng': 20, 'base': 'gói'},
        'Bột giặt OMO 3kg': {'thùng': 4, 'base': 'gói'},
        'Nước giặt Ariel 3.2L': {'thùng': 4, 'base': 'chai'},
        'Nước rửa chén Sunlight 750g': {'thùng': 12, 'base': 'chai'},
        'Nước lau sàn Sunlight 1L': {'thùng': 12, 'base': 'chai'},
        'Kem đánh răng P/S 180g': {'thùng': 36, 'base': 'hộp'},
        'Bàn chải Colgate': {'lốc': 12, 'base': 'cái'},
        'Dầu gội Clear 630g': {'thùng': 6, 'base': 'chai'},
        'Sữa tắm Lifebuoy 850g': {'thùng': 6, 'base': 'chai'},
        'Xà bông Lifebuoy 90g': {'lốc': 6, 'thùng': 72, 'base': 'cục'},
        'Giấy vệ sinh Pulppy 10 cuộn': {'thùng': 6, 'base': 'lốc'},
        'Khăn giấy Tempo 10 gói': {'thùng': 12, 'base': 'lốc'},
        'Băng vệ sinh Diana 8 miếng': {'thùng': 48, 'base': 'gói'},
        'Tã Bobby M 32 miếng': {'thùng': 4, 'base': 'gói'},
        'Thuốc lá Vinataba': {'cây': 10, 'base': 'gói'},
        'Thuốc lá Jet': {'cây': 10, 'base': 'gói'},
        'Pin Panasonic AA': {'hộp': 12, 'base': 'vỉ'},
        'Nhang Quảng Trí bó': {'thùng': 20, 'base': 'bó'}
    }

    df_raw = table(raw, 'SoBanHang.xlsx::Sheet1', 0)
    
    # Drop subtotal/summary rows
    if 'Nội dung' in df_raw.columns:
        mask_subtotal = df_raw['Nội dung'].astype(str).str.contains(r'Tổng|Cộng', case=False, na=False)
        df_raw = df_raw[~mask_subtotal].copy()
        
    df_raw = df_raw.dropna(how='all').reset_index(drop=True)

    # Normalize product names to fix variants like double spaces or case differences
    def normalize_prod_name(name):
        s = str(name).strip()
        s = re.sub(r'\s+', ' ', s)
        # Map known variants
        lower = s.lower()
        if 'thuốc lá jet' in lower:
            return 'Thuốc lá Jet'
        if 'alpenliebe' in lower:
            return 'Kẹo Alpenliebe 100g'
        if 'băng vệ sinh diana' in lower:
            return 'Băng vệ sinh Diana 8 miếng'
        return s

    df_raw['product_name'] = df_raw['Nội dung'].apply(normalize_prod_name)

    status_map = {
        'Đã hoàn thành': 'hoàn thành',
        'trả hàng': 'trả hàng',
        'Không giao được': 'huỷ',
        'đang gửi': 'đang giao'
    }
    
    df_raw['status'] = df_raw['Trạng thái xử lý'].map(status_map).fillna('hoàn thành')
    df_raw['total_payable'] = money_series(df_raw['Tổng tiền'])
    df_raw['order_date'] = date_series(df_raw['ngay_ban'])
    df_raw['unit_price'] = money_series(df_raw['don_gia'])
    df_raw['unit'] = df_raw['Đơn vị (tính)'].astype(str).str.strip()
    
    qty_parsed = []
    for val in df_raw['Số lượng']:
        q, u = split_qty_unit(val)
        qty_parsed.append(q if q is not None else parse_number(val))
    df_raw['qty'] = pd.Series(qty_parsed).fillna(1.0)
    
    if 'Số lượng lẻ' in df_raw.columns:
        qty_base_col = number_series(df_raw['Số lượng lẻ'])
        df_raw['qty_base'] = qty_base_col.fillna(df_raw['qty'])
    else:
        df_raw['qty_base'] = df_raw['qty']

    df_raw['factor'] = np.where(df_raw['qty'] != 0, df_raw['qty_base'] / df_raw['qty'], 1.0)
    df_raw['order_id'] = [f"SoBanHang_r_{i}" for i in range(len(df_raw))]
    df_raw['line_no'] = 1.0
    df_raw['amount'] = df_raw['total_payable']

    orders = pd.DataFrame({
        'order_id': df_raw['order_id'],
        'order_date': df_raw['order_date'],
        'status': df_raw['status'],
        'total_payable': df_raw['total_payable'],
        'goods_total': df_raw['total_payable']
    })

    lines = pd.DataFrame({
        'order_id': df_raw['order_id'],
        'line_no': df_raw['line_no'],
        'product_name': df_raw['product_name'],
        'unit': df_raw['unit'],
        'qty': df_raw['qty'],
        'factor': df_raw['factor'],
        'qty_base': df_raw['qty_base'],
        'unit_price': df_raw['unit_price'],
        'amount': df_raw['amount'],
        'is_fee': False,
        'is_topping': False
    })

    unique_products = df_raw['product_name'].dropna().unique()
    products_list = []
    units_list = []
    
    for prod in unique_products:
        base_u = 'cái'
        if prod in conversion_map:
            base_u = conversion_map[prod]['base']
            for u_name, f_val in conversion_map[prod].items():
                if u_name != 'base':
                    units_list.append({
                        'product_code': None,
                        'product_name': prod,
                        'unit': u_name,
                        'factor': float(f_val),
                        'price': np.nan
                    })
        products_list.append({
            'product_code': None,
            'product_name': prod,
            'group': None,
            'base_unit': base_u,
            'cost_base': np.nan,
            'price': np.nan,
            'aliases': [],
            'is_rx': False,
            'is_goods': True,
            'active': True
        })

    products = pd.DataFrame(products_list)
    units = pd.DataFrame(units_list) if units_list else pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor', 'price'])

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'units': units,
        'customers': pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date', 'group']),
        'payments': pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note']),
        'purchases': pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note', 'lot_id', 'expiry']),
        'returns': pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason']),
        'stock': pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit']),
        'stock_moves': pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance']),
        'lots': pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base']),
        'lot_sales': pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned']),
        'price_history': pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit']),
        'expenses': pd.DataFrame(columns=['date', 'category', 'amount', 'note']),
        'deliveries': pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver']),
        'debt_terms': pd.DataFrame(columns=['order_id', 'days', 'due_date']),
        'debts': pd.DataFrame(columns=['order_id', 'customer_name', 'date', 'amount', 'paid_amount', 'paid_date']),
        'staff': pd.DataFrame(columns=['staff_id', 'staff_name', 'aliases', 'commission_pct', 'start_date']),
        'installments': pd.DataFrame(columns=['order_id', 'customer_id', 'due_date', 'amount_due', 'paid_amount', 'paid_date']),
        'warranty': pd.DataFrame(columns=['date', 'order_id', 'imei', 'product_name', 'customer_name']),
        'cash_shifts': pd.DataFrame(columns=['date', 'shift', 'cash_amount']),
        'suppliers': pd.DataFrame(columns=['supplier_id', 'supplier_name'])
    }
