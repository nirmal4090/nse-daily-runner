# costs: NSE statutory trading costs, 2000 to today

`rates.csv`: one row per charge, segment and period: charge (stt, exchange_txn, ipft, sebi_fee, stamp_duty,
tax_on_charges), segment (equity_delivery, equity_intraday, futures, options, options_exercise; `equity` and `all`
apply to several), side (buy / sell / both), basis (turnover, premium, notional = strike + premium before Jun 2008,
intrinsic_value, or for tax_on_charges: brokerage + exchange fee + SEBI fee), rate_pct, from_date, to_date (blank =
still in force), confidence, source.

`costs.py`: `charges(date, segment, side, turnover=..., premium_value=..., exercise_value=..., brokerage=...)` returns
each charge in rupees, the total, and which low-confidence rows were used. Brokerage is not included (pass yours).

Confidence:
- high: from the Finance Act / NSE or SEBI circular cited in `source` (all STT rows from 2008, NSE exchange fees from
  Jan 2021, SEBI fee from Apr 2019, uniform stamp duty from Jul 2020, GST).
- medium: well-documented but not read from the primary circular (STT 2004-08 detail, NSE fee 2009-20, service-tax
  history, SEBI fee 2017-19).
- low: approximations. NSE fees before Oct 2009 and the options fee level before 2021 (start date of Rs 50/lakh not
  found), the SEBI fee before 2017, and stamp duty before Jul 2020 (it was set by each client's state).

Exchange fee = NSE's top-slab rate, which is what retail brokers pass on; large members paid lower slab rates before
Oct 2024. No STT existed before 1 Oct 2004.
