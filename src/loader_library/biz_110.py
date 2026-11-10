import pandas as pd
import numpy as np

NOTES = """
Business biz_110: Invoice summary CSV (danh_sach_hoa_don.csv).
- Data period: 01/05/2025 to 03/07/2026.
- The dataset consists of header-level order records without line-item (product) details.
- 429 summary/subtotal rows (e.g. 'Cộng ngày...', null 'Mã bill') are filtered out.
- Orders table includes order_id, order_date, status, customer_name, goods_total, total_payable, paid_at_purchase, and revenue (set to goods_total per schema rules for shops without line items).
- Customer names identified as walk-in via `is_walkin` are set to None.
- Status values mapped strictly: 'Hoàn thành' -> 'hoàn thành', 'khách hủy' -> 'huỷ', 'Hoàn trả' -> 'trả hàng', 'Chờ giao' -> 'đang giao'.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    df_raw = table(raw, 'danh_sach_hoa_don.csv', header_row=0)
    
    # Filter out summary / daily total rows and missing order ID rows
    mask_valid = (
        df_raw['Mã bill'].notna() & 
        (df_raw['Mã bill'].astype(str).str.strip() != '') &
        (~df_raw['Bên mua'].astype(str).str.strip().str.lower().str.startswith(('cộng', 'tổng')))
    )
    df = df_raw[mask_valid].copy()
    
    # Parse core fields
    df['order_id'] = df['Mã bill'].astype(str).str.strip()
    df['order_date'] = date_series(df['Ngày giao dịch'])
    
    # Status mapping
    status_map = {
        'hoàn thành': 'hoàn thành',
        'hoan thanh': 'hoàn thành',
        'đã giao': 'hoàn thành',
        'da giao': 'hoàn thành',
        'khách hủy': 'huỷ',
        'khach huy': 'huỷ',
        'huỷ': 'huỷ',
        'huy': 'huỷ',
        'hoàn trả': 'trả hàng',
        'hoan tra': 'trả hàng',
        'trả hàng': 'trả hàng',
        'tra hang': 'trả hàng',
        'chờ giao': 'đang giao',
        'cho giao': 'đang giao',
        'đang giao': 'đang giao',
        'dang giao': 'đang giao'
    }
    
    def parse_status_val(v):
        if pd.isna(v):
            return 'hoàn thành'
        s = str(v).strip().lower()
        return status_map.get(s, 'hoàn thành')
        
    df['status'] = df['Status'].apply(parse_status_val)
    
    # Customer name handling (None for walk-in)
    def clean_cust(v):
        if pd.isna(v):
            return None
        s = str(v).strip()
        if is_walkin(s):
            return None
        return s
        
    df['customer_name'] = df['Bên mua'].apply(clean_cust)
    
    # Money amounts
    df['goods_total'] = money_series(df['Tien hang'])
    df['total_payable'] = money_series(df['TongTien'])
    df['paid_at_purchase'] = money_series(df['Da tra'])
    df['revenue'] = df['goods_total']
    
    orders = df[[
        'order_id', 'order_date', 'status', 'customer_name', 
        'goods_total', 'total_payable', 'paid_at_purchase', 'revenue'
    ]].drop_duplicates(subset=['order_id'])
    
    # Optional empty canonical tables
    lines = pd.DataFrame(columns=['order_id', 'line_no', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount', 'cost_unit', 'is_fee', 'is_topping'])
    products = pd.DataFrame(columns=['product_code', 'product_name', 'group', 'base_unit', 'cost_base', 'price', 'aliases', 'is_rx', 'active_ingredient', 'brand', 'size_label', 'is_goods', 'active'])
    customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date'])
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])

    return {
        'orders': orders,
        'lines': lines,
        'products': products,
        'customers': customers,
        'payments': payments
    }
