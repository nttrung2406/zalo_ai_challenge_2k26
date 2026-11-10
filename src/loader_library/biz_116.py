import pandas as pd
import numpy as np
import re

NOTES = """
Business biz_116: Vật liệu xây dựng (Construction Materials).
- Data source: Bao_cao_ban_hang.xlsx containing sheets:
  1. So_chi_tiet_ban_hang: Detailed sales lines. Columns include Ngày, Mã đơn hàng, Tên hàng hóa, Đơn vị tính, Số lượng, Đơn giá, Thành tiền, Trạng thái, Số lượng quy đổi, Khách hàng.
  2. Danh sách hàng hóa: Product catalog with columns Mã hàng hóa, Tên hàng hóa, Nhóm hàng hóa, Đơn vị tính, Giá vốn, Được bán trực tiếp.
  3. Bảng kê phiếu giao hàng: Delivery slips with Ngày giao hàng, Mã đơn hàng, Lần giao, Tên hàng hóa, Đơn vị tính, Số lượng giao, Biển số xe, Người giao hàng.
  4. Chi tiết công nợ theo hạn: Credit term details with Mã đơn hàng, Số ngày được nợ, Hạn thanh toán.
- Date range: 01/05/2025 to 03/09/2026.
- Payment method: Omitted from orders as raw data does not specify payment method (previously defaulted to 'ghi nợ', now corrected).
- Status mapping: 'ok', 'Thành công' -> 'hoàn thành'; 'khách hủy', 'Không giao được' -> 'huỷ'; 'trả hàng', 'Đã trả hàng' -> 'trả hàng'; 'Đang vận chuyển' -> 'đang giao'.
- Product catalog mapping resolves all name variants and abbreviations to official product codes.
"""

def load(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # 1. Load products catalog
    cat_df = table(raw, 'Bao_cao_ban_hang.xlsx::Danh sách hàng hóa', header_row=0)
    products_list = []
    name_to_code = {}
    name_to_cost = {}
    name_to_base_unit = {}
    
    if not cat_df.empty:
        for _, r in cat_df.iterrows():
            p_code = str(r.get('Mã hàng hóa', '')).strip()
            p_name = str(r.get('Tên hàng hóa', '')).strip()
            group = str(r.get('Nhóm hàng hóa', '')).strip() if pd.notna(r.get('Nhóm hàng hóa')) else None
            base_unit = str(r.get('Đơn vị tính', '')).strip() if pd.notna(r.get('Đơn vị tính')) else None
            cost_base = parse_money(r.get('Giá vốn'))
            
            products_list.append({
                'product_code': p_code if p_code else None,
                'product_name': p_name,
                'group': group,
                'base_unit': base_unit,
                'cost_base': cost_base,
                'price': np.nan,
                'aliases': [],
                'is_rx': False,
                'active_ingredient': None,
                'brand': None,
                'size_label': None,
                'is_goods': True,
                'active': True
            })
            if p_name:
                norm_n = norm_key(p_name)
                name_to_code[norm_n] = p_code
                name_to_code[p_name.lower()] = p_code
                name_to_cost[p_name.lower()] = cost_base
                name_to_base_unit[p_name.lower()] = base_unit

    products = pd.DataFrame(products_list)
    if products.empty:
        products = pd.DataFrame(columns=['product_code', 'product_name', 'group', 'base_unit', 'cost_base', 'price', 'aliases', 'is_rx', 'active_ingredient', 'brand', 'size_label', 'is_goods', 'active'])

    # Additional manual mappings for variants / case differences in sales lines
    extra_name_map = {
        'dinh 5 phan': 'Đinh 5 phân',
        'thép pomina d10 cây 11.7m': 'Thép Pomina D10 cây 11.7m',
        'nước tinh khiết bidrico 20l': 'Nước tinh khiết Bidrico 20L',
        'thép  cuộn phi 8 hòa phát': 'Thép cuộn phi 8 Hòa Phát',
        'kẽm buộc 1mm': 'Kẽm buộc 1mm',
        'bóng led bulb rạng đông a60 9w': 'Bóng LED bulb Rạng Đông A60 9W',
        'cb panasonic mcb 2p 20a': 'CB Panasonic MCB 2P 20A'
    }

    def resolve_product(raw_name):
        if not raw_name or pd.isna(raw_name):
            return None, None, None, np.nan
        cleaned = str(raw_name).strip()
        lower_n = cleaned.lower()
        if lower_n in extra_name_map:
            cleaned = extra_name_map[lower_n]
            lower_n = cleaned.lower()
        
        p_code = name_to_code.get(lower_n) or name_to_code.get(norm_key(cleaned))
        cost_u = name_to_cost.get(lower_n, np.nan)
        b_unit = name_to_base_unit.get(lower_n)
        return p_code, cleaned, b_unit, cost_u

    # 2. Load Sales Detail (So_chi_tiet_ban_hang)
    sales_raw = table(raw, 'Bao_cao_ban_hang.xlsx::So_chi_tiet_ban_hang', header_row=0)
    
    orders_list = []
    lines_list = []
    
    if not sales_raw.empty:
        if 'Mã đơn hàng' in sales_raw.columns:
            sales_raw = sales_raw[sales_raw['Mã đơn hàng'].notna() & (sales_raw['Mã đơn hàng'].astype(str).str.strip() != '')].copy()
            sales_raw = sales_raw[~sales_raw['Mã đơn hàng'].astype(str).str.lower().str.contains('tổng|cộng', na=False)]

        def get_factor_and_base(pname, unit, raw_qty, raw_qty_base):
            pname_lower = str(pname).lower()
            unit_lower = str(unit).lower()
            
            # Determine factor
            factor = 1.0
            if 'tấn' in unit_lower:
                if 'xi măng' in pname_lower:
                    factor = 20.0
            elif 'xe 4m3' in unit_lower or 'xe' in unit_lower:
                factor = 4.0
            elif 'thiên' in unit_lower:
                factor = 1000.0
            elif 'cuộn' in unit_lower:
                if 'lưới b40' in pname_lower:
                    factor = 10.0
                elif 'bạt xanh cam' in pname_lower:
                    factor = 200.0
                elif 'dây điện' in pname_lower:
                    factor = 100.0
            elif 'cây' in unit_lower and 'băng keo' in pname_lower:
                factor = 10.0

            try:
                q = float(raw_qty) if pd.notna(raw_qty) else 1.0
            except:
                q = 1.0

            # If raw_qty_base is provided, verify/use it
            if pd.notna(raw_qty_base):
                try:
                    q_base = float(raw_qty_base)
                except:
                    q_base = q * factor
            else:
                q_base = q * factor

            return factor, q_base

        status_map = {
            'ok': 'hoàn thành',
            'thành công': 'hoàn thành',
            'đã giao': 'hoàn thành',
            'khách hủy': 'huỷ',
            'không giao được': 'huỷ',
            'trả hàng': 'trả hàng',
            'đã trả hàng': 'trả hàng',
            'đang vận chuyển': 'đang giao'
        }

        grouped = sales_raw.groupby('Mã đơn hàng', sort=False)
        for order_id, group in grouped:
            first_row = group.iloc[0]
            order_date = parse_date(first_row.get('Ngày'))
            
            status = 'hoàn thành'
            for _, r in group.iterrows():
                st = str(r.get('Trạng thái', '')).strip().lower()
                mapped_st = status_map.get(st, 'hoàn thành')
                if mapped_st == 'trả hàng':
                    status = 'trả hàng'
                    break
                elif mapped_st == 'huỷ' and status != 'trả hàng':
                    status = 'huỷ'
                elif mapped_st == 'đang giao' and status not in ['trả hàng', 'huỷ']:
                    status = 'đang giao'

            cust_name = str(first_row.get('Khách hàng', 'Khách lẻ')).strip()
            if not cust_name or cust_name.lower() in ['nan', 'none', '']:
                cust_name = 'Khách lẻ'

            goods_total = 0.0
            order_lines = []
            
            for idx, r in group.iterrows():
                raw_pname = r.get('Tên hàng hóa')
                p_code, pname, _, cost_u = resolve_product(raw_pname)
                unit = str(r.get('Đơn vị tính', '')).strip()
                
                qty_val = r.get('Số lượng')
                if isinstance(qty_val, (int, float)):
                    qty = float(qty_val)
                else:
                    qty = parse_number(qty_val)
                    if pd.isna(qty):
                        qty = 1.0

                unit_price = parse_money(r.get('Đơn giá'))
                amount = parse_money(r.get('Thành tiền'))
                if pd.isna(amount):
                    amount = qty * (unit_price if pd.notna(unit_price) else 0.0)

                goods_total += amount

                factor, qty_base = get_factor_and_base(pname, unit, qty, r.get('Số lượng quy đổi'))

                order_lines.append({
                    'order_id': str(order_id),
                    'line_no': float(len(order_lines) + 1),
                    'product_code': p_code,
                    'product_name': pname if pname else str(raw_pname),
                    'unit': unit,
                    'qty': qty,
                    'factor': factor,
                    'qty_base': qty_base,
                    'unit_price': unit_price if pd.notna(unit_price) else 0.0,
                    'line_discount': 0.0,
                    'amount': amount,
                    'cost_unit': cost_u if pd.notna(cost_u) else np.nan,
                    'is_fee': False,
                    'is_topping': False
                })

            orders_list.append({
                'order_id': str(order_id),
                'order_date': order_date if pd.notna(order_date) else pd.Timestamp('2025-05-01'),
                'status': status,
                'customer_id': None,
                'customer_name': cust_name,
                'goods_total': goods_total,
                'total_payable': goods_total,
                'branch': None,
                'note': None
            })
            lines_list.extend(order_lines)

    orders = pd.DataFrame(orders_list)
    lines = pd.DataFrame(lines_list)

    if orders.empty:
        orders = pd.DataFrame(columns=['order_id', 'order_date', 'status', 'customer_name', 'goods_total', 'total_payable'])
    if lines.empty:
        lines = pd.DataFrame(columns=['order_id', 'line_no', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_price', 'line_discount', 'amount', 'cost_unit', 'is_fee', 'is_topping'])

    # 3. Load deliveries (Bảng kê phiếu giao hàng)
    deliv_raw = table(raw, 'Bao_cao_ban_hang.xlsx::Bảng kê phiếu giao hàng', header_row=0)
    deliveries_list = []
    if not deliv_raw.empty:
        for _, r in deliv_raw.iterrows():
            raw_pname = r.get('Tên hàng hóa')
            p_code, pname, _, _ = resolve_product(raw_pname)
            deliveries_list.append({
                'order_id': str(r.get('Mã đơn hàng', '')).strip(),
                'delivery_date': parse_date(r.get('Ngày giao hàng')),
                'trip_no': float(r.get('Lần giao', 1)) if pd.notna(r.get('Lần giao')) else 1.0,
                'product_code': p_code,
                'product_name': pname if pname else str(raw_pname),
                'unit': str(r.get('Đơn vị tính', '')).strip(),
                'qty': float(r.get('Số lượng giao', 0)) if pd.notna(r.get('Số lượng giao')) else 0.0,
                'qty_base': float(r.get('Số lượng giao', 0)) if pd.notna(r.get('Số lượng giao')) else 0.0,
                'vehicle': str(r.get('Biển số xe', '')).strip(),
                'driver': str(r.get('Người giao hàng', '')).strip()
            })
    deliveries = pd.DataFrame(deliveries_list)
    if deliveries.empty:
        deliveries = pd.DataFrame(columns=['order_id', 'delivery_date', 'trip_no', 'product_code', 'product_name', 'unit', 'qty', 'qty_base', 'vehicle', 'driver'])

    # 4. Load credit terms (Chi tiết công nợ theo hạn)
    debt_raw = table(raw, 'Bao_cao_ban_hang.xlsx::Chi tiết công nợ theo hạn', header_row=0)
    debt_terms_list = []
    if not debt_raw.empty:
        for _, r in debt_raw.iterrows():
            debt_terms_list.append({
                'order_id': str(r.get('Mã đơn hàng', '')).strip(),
                'days': float(r.get('Số ngày được nợ', 30)) if pd.notna(r.get('Số ngày được nợ')) else 30.0,
                'due_date': parse_date(r.get('Hạn thanh toán'))
            })
    debt_terms = pd.DataFrame(debt_terms_list)
    if debt_terms.empty:
        debt_terms = pd.DataFrame(columns=['order_id', 'days', 'due_date'])

    # Default empty canonical tables for others required by schema
    units = pd.DataFrame(columns=['product_code', 'product_name', 'unit', 'factor', 'price'])
    customers = pd.DataFrame(columns=['customer_id', 'customer_name', 'phone', 'gender', 'address', 'register_date'])
    payments = pd.DataFrame(columns=['order_id', 'pay_time', 'amount', 'method', 'customer_id', 'note'])
    purchases = pd.DataFrame(columns=['receipt_id', 'receipt_date', 'supplier', 'product_code', 'product_name', 'unit', 'qty', 'factor', 'qty_base', 'unit_cost', 'amount', 'cancelled', 'note'])
    returns = pd.DataFrame(columns=['order_id', 'return_time', 'product_code', 'product_name', 'qty', 'qty_base', 'amount', 'reason'])
    stock = pd.DataFrame(columns=['product_code', 'product_name', 'qty_base', 'as_of', 'unit'])
    stock_moves = pd.DataFrame(columns=['product_code', 'time', 'qty_base', 'kind', 'doc_id', 'balance'])
    lots = pd.DataFrame(columns=['lot_id', 'product_code', 'product_name', 'receipt_id', 'receipt_date', 'expiry', 'qty_base_in', 'unit_cost_base'])
    lot_sales = pd.DataFrame(columns=['order_id', 'line_no', 'lot_id', 'qty_base', 'qty_base_returned'])
    price_history = pd.DataFrame(columns=['product_code', 'product_name', 'start_date', 'price', 'unit'])
    expenses = pd.DataFrame(columns=['date', 'category', 'amount', 'note'])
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
