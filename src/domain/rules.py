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
from .metrics.debt import (debt_age, debt_by_customer, debt_by_order, new_debt, paid_until, repayments,
                           total_debt)
from .metrics.inventory import (avg_purchase_price, big_unit_split, inventory_value, out_of_stock, price_increase_dates,
                                price_increase_effect, price_on, purchase_total, purchased_qty_base, purchases_in,
                                sold_qty_base, stock_at, unit_factor, unsold_products)
from .metrics.sales import (avg_order_value, cancel_rate, cancelled_count, customer_metric, customers_bought,
                            daily_revenue, monthly_revenue, order_count, product_qty, rank, revenue, staff_metric,
                            top_customers, top_products)
from .numbers import money, pct, pct_change, round_half_up
from .parsing import is_walkin, norm_key, split_phone, strip_accents
from .periods import (Period, _d, before_tet, calendar, day, days, last_month, last_n_days, last_week, lunar_to_solar, month,
                      month_noyear, prev_month_same_days, prev_period, quarter, quarter_noyear, set_calendar, tet,
                      this_month, this_week, today, until, weekday_count, year, yesterday, ytd)

_MODULES = dict(dt=dt, difflib=difflib, math=math, re=re, np=np, pd=pd)


def answer_namespace(B, answer_fn):
    """Globals for one answer program: library names, common modules, `B` and the answer() collector."""
    ns = {k: v for k, v in globals().items() if not k.startswith("__") and k not in ("answer_namespace",)}
    ns.update(_MODULES)
    ns.update(B=B, answer=answer_fn)
    return ns
