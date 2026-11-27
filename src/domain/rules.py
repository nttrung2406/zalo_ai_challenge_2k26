"""Facade of the rules library: every name generated answer code may use (see application/prompts/answer.py API_DOC)."""
import datetime as dt
import difflib
import math
import re

import numpy as np
import pandas as pd

from .answer import answer
from .business import VALID, Biz
from .errors import Unanswerable
from .metrics.debt import (CREDIT, debt_age, debt_age_buckets, debt_by_customer, debt_by_order, debt_older_than,
                           debt_table, debtor_count, due_orders, installment_overdue, installment_remaining,
                           installments_due_count, installments_state, new_debt, overdue_customers, paid_until,
                           purchase_paid, repayments, total_debt)
from .metrics.industry import (attr_qty, attr_share, avg_ticket_value, catalog_qty, ingredient_products, job_labels,
                               job_tickets, model_revenue, name_size, new_members, order_extra, payable_total,
                               phone_brand, phone_lines, phone_model, phones_sold, regular_vehicles, rx_products,
                               size_qty, ticket_count, trade_in_total, vehicle_count, warrantied_units,
                               warranty_by_model, warranty_count, warranty_rate, warranty_rows, warranty_tickets)
from .metrics.inventory import (avg_purchase_price, base_units, big_unit_split, expiring_lots, expiring_products,
                                expiring_value, inventory_value, lot_stock, main_supplier, nearest_expiry, out_of_stock,
                                price_increase_dates, price_increase_effect, price_on, purchase_total,
                                purchased_qty_base, purchases_in, sold_qty_base, stock_at, supplier_metric,
                                supplier_name, top_supplier, unit_factor, unit_qty, unsold_products)
from .metrics.ops import cash_collected, cash_shift_report, delivered_qty, delivery_trips, multi_trip_orders
from .metrics.profit import expenses_total, gross_profit, most_profitable, net_profit, profit_by_product
from .metrics.sales import (avg_order_value, best_month, big_spender, busiest_day, cancel_rate, cancelled_count,
                            commission, commission_table, count_days_at_least, count_orders_at_least, customer_metric,
                            customers_bought, daily_orders, daily_revenue, fickle_customer, filter_orders,
                            has_time_of_day, loyal_customer, monthly_revenue, order_count, peak_hour, popular_product,
                            product_qty, rank, revenue, staff_attr, staff_display, staff_metric, top_customers,
                            top_products, top_staff, weekday_avg)
from .numbers import money, pct, pct_change, round_half_up
from .parsing import is_walkin, norm_key, split_phone, strip_accents
from .synonyms import canon_name
from .periods import (Period, _d, before_tet, calendar, day, days, last_month, last_n_days, last_week, lunar_to_solar, month,
                      parse_lunar, holiday, days_before, rainy_season, dry_season, trend_months,
                      month_noyear, prev_month_same_days, prev_period, quarter, quarter_noyear, set_calendar, tet,
                      this_month, this_week, today, until, weekday_count, year, yesterday, ytd)

_MODULES = dict(dt=dt, difflib=difflib, math=math, re=re, np=np, pd=pd)


def answer_namespace(B, answer_fn):
    """Globals for one answer program: library names, common modules, `B` and the answer() collector."""
    ns = {k: v for k, v in globals().items() if not k.startswith("__") and k not in ("answer_namespace",)}
    ns.update(_MODULES)
    ns.update(B=B, answer=answer_fn)
    return ns
