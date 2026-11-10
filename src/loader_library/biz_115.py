import pandas as pd
import numpy as np
import re

NOTES = """
biz_115: Vật liệu xây dựng (Construction Materials Store)
Data Date Range: 01/02/2025 to 16/05/2026.

Tables Covered:
1. orders: One row per sales order / invoice aggregated from So_chi_tiet_ban_hang (monthly sheets).
   - order_id: Extracted directly from 'Mã đơn hàng' (e.g., ORD000001).
   - order_date: Parsed from 'Ngày'.
   - status: Mapped from 'Trạng thái' ('Đã hoàn thành' -> 'hoàn thành', 'Đã hủy' -> 'huỷ', 'Đã trả hàng' -> 'trả hàng', 'Đang giao hàng' -> 'đang giao').
   - customer_name: 'Khách hàng' (kl/khách lẻ mapped to None for walk-in).
   - total_payable: Sum of line amounts per order.
2. lines: One row per order line.
   - product_name: 'Tên hàng hóa'.
   - unit: 'Đơn vị tính'.
   - qty: Parsed via parse_number from 'Số lượng'.
   - qty_base: 'Số lượng quy đổi' (already represents base units).
   - unit_price: 'Đơn giá'.
   - line_discount: Calculated as (qty * unit_price - amount) when positive.
   - amount: 'Thành tiền'.
3. products: Item catalog from 'Danh sách hàng hóa.xlsx'.
   - product_code: 'Mã hàng hóa'.
   - product_name: 'Tên hàng hóa'.
   - group: 'Nhóm hàng hóa'.
   - base_unit: 'Đơn vị tính'.
   - cost_base: 'Giá vốn'.
4. deliveries: From 'Bảng kê phiếu giao hàng.xlsx'.
   - order_id: 'Mã đơn hàng'.
   - delivery_date: 'Ngày giao hàng'.
   - trip_no: 'Lần giao'.
   - product_name: 'Tên hàng hóa'.
   - unit: 'Đơn vị tính'.
   - qty_base: 'Số lượng giao'.
   - vehicle: 'Biển số xe'.
   - driver: 'Người giao hàng'.
5. debt_terms:
   - 'Chi tiết công nợ theo hạn.xlsx' provides payment terms.
"""

def load(raw) -> dict[str, pd.DataFrame]:
    res = {}

    # 1. Products catalog
    prod_raw = table(raw, 'Danh sách hàng hóa.xlsx::Sheet1', 0)
    if not prod_raw.empty:
        products = pd.DataFrame()
        products['product_code'] = prod_raw.get('Mã hàng hóa')
        products['product_name'] = prod_raw.get('Tên hàng hóa')
        products['group'] = prod_raw.get('Nhóm hàng hóa')
        products['base_unit'] = prod_raw.get('Đơn vị tính')
        products['cost_base'] = money_series(prod_raw.get('Giá vốn'))
        products['is_goods'] = True
        products['active'] = True
        res['products'] = products

    # 2. Sales details (So_chi_tiet_ban_hang)
    sales_keys = [k for k in raw.keys() if 'So_chi_tiet_ban_hang.xlsx' in k]
    if sales_keys:
        sales_df = stack(raw, sales_keys, 0)
        if not sales_df.empty:
            sales_df = sales_df.dropna(subset=['Mã đơn hàng'])
            
            # Clean and parse columns
            sales_df['order_date'] = date_series(sales_df.get('Ngày'))
            sales_df['order_id'] = sales_df.get('Mã đơn hàng').astype(str).str.strip()
            sales_df['product_name'] = sales_df.get('Tên hàng hóa').astype(str).str.strip()
            sales_df['unit'] = sales_df.get('Đơn vị tính').astype(str).str.strip()
            sales_df['qty'] = number_series(sales_df.get('Số lượng'))
            sales_df['qty_base'] = number_series(sales_df.get('Số lượng quy đổi'))
            sales_df['unit_price'] = money_series(sales_df.get('Đơn giá'))
            sales_df['amount'] = money_series(sales_df.get('Thành tiền'))
            
            # Compute line discount if amount differs from qty * unit_price
            raw_calc_amt = sales_df['qty'] * sales_df['unit_price']
            sales_df['line_discount'] = np.where(
                raw_calc_amt > sales_df['amount'], 
                raw_calc_amt - sales_df['amount'], 
                0.0
            )
            
            raw_status = sales_df.get('Trạng thái').astype(str).str.strip()
            status_map = {
                'Đã hoàn thành': 'hoàn thành',
                'Đã hủy': 'huỷ',
                'Đã trả hàng': 'trả hàng',
                'Đang giao hàng': 'đang giao'
            }
            sales_df['status_mapped'] = raw_status.map(status_map).fillna('hoàn thành')
            
            raw_cust = sales_df.get('Khách hàng').astype(str).str.strip()
            is_walk = raw_cust.str.lower().isin(['kl', 'khách lẻ', 'nan', '']) | raw_cust.isna()
            sales_df['customer_name'] = np.where(is_walk, None, raw_cust)

            # Build lines
            lines = pd.DataFrame()
            lines['order_id'] = sales_df['order_id']
            lines['line_no'] = sales_df.groupby('order_id').cumcount() + 1.0
            lines['product_name'] = sales_df['product_name']
            lines['unit'] = sales_df['unit']
            lines['qty'] = sales_df['qty']
            lines['qty_base'] = sales_df['qty_base']
            lines['unit_price'] = sales_df['unit_price']
            lines['line_discount'] = sales_df['line_discount']
            lines['amount'] = sales_df['amount']
            lines['factor'] = np.where(lines['qty'] != 0, lines['qty_base'] / lines['qty'], 1.0)
            res['lines'] = lines.drop_duplicates().reset_index(drop=True)

            # Build orders
            def aggregate_status(s):
                if 'trả hàng' in s.values:
                    return 'trả hàng'
                if 'huỷ' in s.values:
                    return 'huỷ'
                if 'đang giao' in s.values:
                    return 'đang giao'
                return s.iloc[0]

            order_status = sales_df.groupby('order_id')['status_mapped'].agg(aggregate_status)
            order_date = sales_df.groupby('order_id')['order_date'].first()
            order_cust = sales_df.groupby('order_id')['customer_name'].first()
            order_total = sales_df.groupby('order_id')['amount'].sum()

            orders = pd.DataFrame({
                'order_id': order_status.index,
                'order_date': order_date.values,
                'status': order_status.values,
                'customer_name': order_cust.values,
                'total_payable': order_total.values
            })
            res['orders'] = orders.reset_index(drop=True)

    # 3. Deliveries (Bảng kê phiếu giao hàng.xlsx)
    deliv_raw = table(raw, 'Bảng kê phiếu giao hàng.xlsx::Sheet1', 0)
    if not deliv_raw.empty:
        deliveries = pd.DataFrame()
        deliveries['order_id'] = deliv_raw.get('Mã đơn hàng').astype(str).str.strip()
        deliveries['delivery_date'] = date_series(deliv_raw.get('Ngày giao hàng'))
        deliveries['trip_no'] = number_series(deliv_raw.get('Lần giao'))
        deliveries['product_name'] = deliv_raw.get('Tên hàng hóa').astype(str).str.strip()
        deliveries['unit'] = deliv_raw.get('Đơn vị tính').astype(str).str.strip()
        deliveries['qty_base'] = number_series(deliv_raw.get('Số lượng giao'))
        deliveries['qty'] = deliveries['qty_base']
        deliveries['vehicle'] = deliv_raw.get('Biển số xe')
        deliveries['driver'] = deliv_raw.get('Người giao hàng')
        res['deliveries'] = deliveries.reset_index(drop=True)

    # 4. Debt terms (Chi tiết công nợ theo hạn.xlsx)
    debt_raw = table(raw, 'Chi tiết công nợ theo hạn.xlsx::Sheet1', 0)
    if not debt_raw.empty:
        debt_terms = pd.DataFrame()
        debt_terms['order_id'] = debt_raw.get('Mã đơn hàng').astype(str).str.strip()
        debt_terms['days'] = number_series(debt_raw.get('Số ngày được nợ'))
        debt_terms['due_date'] = date_series(debt_raw.get('Hạn thanh toán'))
        res['debt_terms'] = debt_terms.reset_index(drop=True)

    return res
