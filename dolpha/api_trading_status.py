"""
거래 상태 조회 API 엔드포인트 (Django Ninja)

TradeEntry DB + KIS 실계좌 데이터를 합산하여 stock_code 키 딕셔너리로 반환합니다.
avg_price는 KIS 실계좌 기준값을 우선 사용합니다.
"""

import logging
from datetime import date as date_type

from django.db.models import Q, Sum
from django.http import JsonResponse
from ninja import Router

from .api_mypage_ninja import get_authenticated_user
from myweb.models import TradeEntry, TradingConfig, TradingDefaults, StockAnalysis, Company, DailyAccountSnapshot

logger = logging.getLogger(__name__)
trading_status_router = Router()


@trading_status_router.get("/account-balance")
def get_account_balance(request, account_id: int = None):
    """
    KIS 계좌 잔고 조회 (총 평가금액, 예수금, 주식 평가금액, 평가손익)

    account_id 미지정 시 사용자의 기본 계좌를 조회합니다.
    """
    try:
        user = get_authenticated_user(request)
        if not user:
            return JsonResponse({"error": "인증이 필요합니다."}, status=401)
        try:
            from dolpha.kis.auth import KisCredentialError
            from dolpha.kis.credentials import credential_for_account
            from dolpha.kis.trade import GetBalance
            from dolpha.strategy_account import get_default_account
            from myweb.models import KisAccount

            if account_id is not None:
                account = KisAccount.objects.filter(
                    user=user, pk=account_id, is_active=True
                ).first()
            else:
                account = get_default_account(user)

            if account is None:
                return JsonResponse({
                    "success": False,
                    "error": "등록된 KIS 계좌가 없습니다. 마이페이지에서 계좌를 먼저 등록하세요.",
                }, status=404)

            credential = credential_for_account(account)
            balance = GetBalance(credential)
            return JsonResponse({
                "success": True,
                "data": balance,
                "account": {"id": account.pk, "name": account.name, "account_type": account.account_type},
            })
        except KisCredentialError as e:
            return JsonResponse({"success": False, "error": str(e)}, status=400)
        except Exception as e:
            return JsonResponse({"success": False, "error": str(e)}, status=503)
    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=500)


def _calc_db_net_position(user, stock_code: str, buys: list) -> tuple[int, int]:
    """종목의 DB 장부상 순수량과 평균매수가(원)를 반환합니다.

    _config_net_position 규칙과 동일하게 현재 사이클 첫 매수 이후
    체결 매도(SELL, FILLED)를 차감하고, 평단가는 총 매수 가중평균을 사용합니다.
    """
    if not buys:
        return 0, 0

    buy_qty = sum(e.filled_quantity for e in buys)
    if buy_qty <= 0:
        return 0, 0

    sold_qty = (
        TradeEntry.objects.filter(
            user=user,
            stock_code=stock_code,
            trade_type="SELL",
            status="FILLED",
        )
        .filter(
            Q(filled_at__gte=buys[0].filled_at)
            | Q(filled_at__isnull=True, created_at__gte=buys[0].created_at)
        )
        .aggregate(total=Sum("filled_quantity"))["total"]
        or 0
    )
    net_qty = max(0, buy_qty - sold_qty)
    total_amount = sum(float(e.filled_price) * e.filled_quantity for e in buys)
    avg_price = round(total_amount / buy_qty)
    return net_qty, avg_price


@trading_status_router.get("/trading-status")
def get_trading_status(request):
    """
    현재 거래 상태 및 포지션 정보를 stock_code 키 딕셔너리로 반환합니다.

    반환 형식:
    {
      "success": true,
      "data": {
        "272210": {
          "actual_entries": 1,
          "total_possible_entries": 2,
          "position_sum": 50.0,
          "total_quantity": 1902,
          "avg_price": 131397.0,   ← KIS 실제 평균단가 (반올림 정수)
          "holding_amount": 249,997,194.0
        }
      }
    }
    """
    try:
        user = get_authenticated_user(request)
        if not user:
            return JsonResponse({"error": "인증이 필요합니다."}, status=401)

        # KIS 계좌 보유 현황 조회
        # 전략마다 계좌가 다를 수 있으므로, 사용자가 실제 쓰는 계좌들을 모두 모아 합친다.
        kis_holdings = {}
        has_account_failure = False
        try:
            from dolpha.kis.credentials import credential_for_account
            from dolpha.kis.trade import GetMyStockList
            from dolpha.strategy_account import get_active_accounts

            for account in get_active_accounts(user):
                try:
                    credential = credential_for_account(account)
                    stocks = GetMyStockList(credential)
                except Exception as account_err:
                    has_account_failure = True
                    logger.warning(
                        "[거래상태] 계좌 '%s' 조회 실패: %s",
                        account.name,
                        account_err,
                        exc_info=True,
                    )
                    continue
                for s in stocks:
                    code = s["StockCode"]
                    kis_holdings[code] = {
                        "qty": int(s["StockAmt"]),
                        "avg_price": round(float(s["StockAvgPrice"])),
                        "current_price": round(float(s["StockNowPrice"])),
                        "profit_loss_amount": round(float(s["StockRevenueMoney"])),
                        "profit_loss_rate": float(s["StockRevenueRate"]),
                        "stock_name": s["StockName"],
                    }
        except Exception as kis_err:
            has_account_failure = True
            logger.error("[거래상태] KIS 계좌 목록 조회 실패: %s", kis_err, exc_info=True)

        # 유저 TradingDefaults (트레일링 스탑 설정)
        try:
            defaults = TradingDefaults.objects.get(user=user)
        except TradingDefaults.DoesNotExist:
            defaults = None

        # 활성 매수 체결 내역 (FILLED BUY만)
        active_entries = TradeEntry.objects.filter(
            user=user,
            trade_type="BUY",
            status="FILLED",
        ).order_by("filled_at")

        entries_by_code: dict = {}
        for e in active_entries:
            entries_by_code.setdefault(e.stock_code, []).append(e)

        configs = {}
        for c in TradingConfig.objects.filter(user=user).order_by("is_active", "updated_at"):
            configs[c.stock_code] = c

        strategy_labels = dict(TradingConfig.STRATEGY_TYPES)

        # 활성 계좌 조회가 모두 성공하면 KIS 실제 잔고만 기준으로 한다.
        # 계좌 조회가 실패한 경우에만 DB 기록 종목을 후보에 포함한다.
        if has_account_failure:
            all_codes = set(entries_by_code.keys()) | set(kis_holdings.keys())
        else:
            all_codes = set(kis_holdings.keys())

        # ATR 일괄 조회 (종목코드 → atr)
        atr_by_code: dict = {}
        for code in all_codes:
            try:
                company = Company.objects.filter(code=code).first()
                if company:
                    analysis = StockAnalysis.objects.filter(code=company).order_by("-date").first()
                    if analysis and analysis.atr > 0:
                        atr_by_code[code] = float(analysis.atr)
            except Exception:
                pass

        data = {}
        for code in all_codes:
            entries = entries_by_code.get(code, [])
            config = configs.get(code)
            kis = kis_holdings.get(code, {})

            db_net_qty, db_avg_price = _calc_db_net_position(user, code, entries)

            # KIS 보유 수량/평단가 우선
            if kis and kis["qty"] > 0:
                total_qty = kis["qty"]
                avg_price = kis["avg_price"]
                current_price = kis.get("current_price")
                profit_loss_amount = kis.get("profit_loss_amount")
                profit_loss_rate = kis.get("profit_loss_rate")
                stock_name_kis = kis.get("stock_name")
                source = "kis"
                quantity_mismatch = db_net_qty != total_qty
                mismatch_warning = (
                    f"DB 순수량({db_net_qty}주)과 KIS 실제 잔고({total_qty}주)가 일치하지 않습니다."
                    if quantity_mismatch
                    else None
                )
            elif has_account_failure and db_net_qty > 0:
                total_qty = db_net_qty
                avg_price = db_avg_price
                current_price = None
                profit_loss_amount = None
                profit_loss_rate = None
                stock_name_kis = None
                source = "db_fallback"
                quantity_mismatch = False
                mismatch_warning = None
            else:
                continue

            actual_entries = len(entries)
            pyramiding_count = config.pyramiding_count if config else 0
            total_possible_entries = pyramiding_count + 1

            position_sum = 0.0
            if config and config.positions:
                used = config.positions[:actual_entries]
                total_ratio = sum(config.positions[:total_possible_entries]) or 1
                position_sum = sum(used) / total_ratio * 100.0

            atr = atr_by_code.get(code)
            mode = config.trading_mode if config else "manual"

            # ── 손절가 계산 ──────────────────────────────────────────
            stop_price = None
            if config:
                if mode == "manual" and config.stop_loss:
                    stop_price = round(avg_price * (1 - config.stop_loss / 100.0))
                elif mode in ("atr", "turtle") and atr and config.stop_loss:
                    stop_price = round(avg_price - atr * config.stop_loss)

            # ── 트레일링 스탑가 계산 ──────────────────────────────────
            trailing_stop_price = None
            if config and defaults:
                peak = config.trailing_stop_peak_price
                if mode == "manual":
                    use_ts = defaults.manual_use_trailing_stop
                    ts_value = defaults.manual_trailing_stop_percent
                    if use_ts and peak:
                        trailing_stop_price = round(max(avg_price, peak * (1 - ts_value / 100.0)))
                else:  # atr/turtle
                    use_ts = defaults.turtle_use_trailing_stop
                    ts_value = defaults.turtle_trailing_stop_percent
                    if use_ts and peak and atr:
                        trailing_stop_price = round(max(avg_price, peak - atr * ts_value))

            # ── 분할 매수 진입가·비중 (차수별, 실제 가격 환산) ──────────
            # 1차 체결가를 기준가로 사용 (trading_engine과 동일 로직)
            initial_entry = next(
                (e for e in entries if getattr(e, "entry_type", None) == "INITIAL"),
                entries[0] if entries else None,
            )
            base_price = float(initial_entry.filled_price) if initial_entry else config.entry_point if config else None

            entry_slots = []  # [{price, weight, raw_trigger, is_done}]

            if config:
                # 1차
                positions_list = config.positions or []
                total_weight = sum(positions_list[:total_possible_entries]) or 1
                entry_slots.append({
                    "label": "1차",
                    "price": round(config.entry_point) if config.entry_point else None,
                    "weight": round(positions_list[0] / total_weight * 100, 1) if positions_list else None,
                    "is_done": actual_entries >= 1,
                })

                # 2차~
                for idx, raw in enumerate(config.pyramiding_entries or []):
                    price = None
                    try:
                        if raw and str(raw).strip():
                            raw_str = str(raw).strip()
                            if mode == "manual":
                                pct = float(raw_str.lstrip("+")) / 100.0
                                if base_price:
                                    price = round(base_price * (1 + pct))
                            else:  # atr/turtle
                                multiplier = float(raw_str)
                                if base_price and atr:
                                    price = round(base_price + atr * multiplier)
                    except (TypeError, ValueError):
                        pass

                    slot_idx = idx + 1  # 0-based positions index for this pyramiding slot
                    w = positions_list[slot_idx] / total_weight * 100 if len(positions_list) > slot_idx else None
                    entry_slots.append({
                        "label": f"{idx + 2}차",
                        "price": price,
                        "weight": round(w, 1) if w is not None else None,
                        "is_done": actual_entries >= idx + 2,
                    })

            # ── 분할 매도 설정 ────────────────────────────────────────────
            staged_exit_info = None
            if defaults and defaults.staged_exit_type != "none":
                exit_type = defaults.staged_exit_type
                completed_stages = list(config.staged_exit_completed_stages or []) if config else []

                stages = []
                if exit_type == "ma":
                    for i, (period, sell_pct) in enumerate([
                        (defaults.ma_stage1_period, defaults.ma_stage1_sell_pct),
                        (defaults.ma_stage2_period, defaults.ma_stage2_sell_pct),
                        (defaults.ma_stage3_period, defaults.ma_stage3_sell_pct),
                    ], start=1):
                        stages.append({
                            "stage": i,
                            "trigger": f"MA{period} 이탈",
                            "sell_pct": sell_pct,
                            "is_done": i in completed_stages,
                        })
                elif exit_type == "dead_cross":
                    for i, (short, long, sell_pct) in enumerate([
                        (defaults.dc_stage1_short, defaults.dc_stage1_long, defaults.dc_stage1_sell_pct),
                        (defaults.dc_stage2_short, defaults.dc_stage2_long, defaults.dc_stage2_sell_pct),
                        (defaults.dc_stage3_short, defaults.dc_stage3_long, defaults.dc_stage3_sell_pct),
                    ], start=1):
                        stages.append({
                            "stage": i,
                            "trigger": f"MA{short}/MA{long} 데드크로스",
                            "sell_pct": sell_pct,
                            "is_done": i in completed_stages,
                        })
                elif exit_type == "new_low":
                    for i, (days, sell_pct) in enumerate([
                        (defaults.nl_stage1_days, defaults.nl_stage1_sell_pct),
                        (defaults.nl_stage2_days, defaults.nl_stage2_sell_pct),
                        (defaults.nl_stage3_days, defaults.nl_stage3_sell_pct),
                    ], start=1):
                        stages.append({
                            "stage": i,
                            "trigger": f"{days}일 신저가",
                            "sell_pct": sell_pct,
                            "is_done": i in completed_stages,
                        })

                exit_type_label = {
                    "ma": "이동평균선",
                    "dead_cross": "데드크로스",
                    "new_low": "N일 신저가",
                }.get(exit_type, exit_type)

                staged_exit_info = {
                    "type": exit_type,
                    "type_label": exit_type_label,
                    "stages": stages,
                }

            strategy_type = None
            if config and config.strategy_type:
                strategy_type = config.strategy_type
            elif entries:
                entry_with_cfg = next((e for e in entries if getattr(e, "trading_config_id", None)), None)
                if entry_with_cfg and entry_with_cfg.trading_config:
                    strategy_type = entry_with_cfg.trading_config.strategy_type

            strategy_label = strategy_labels.get(strategy_type, strategy_type) if strategy_type else None

            data[code] = {
                "stock_name": config.stock_name if config else (stock_name_kis or code),
                "strategy_type": strategy_type,
                "strategy_label": strategy_label,
                "trading_mode": mode,
                "actual_entries": actual_entries,
                "total_possible_entries": total_possible_entries,
                "position_sum": round(position_sum, 1),
                "total_quantity": total_qty,
                "avg_price": avg_price,
                "current_price": current_price,
                "profit_loss_amount": profit_loss_amount,
                "profit_loss_rate": profit_loss_rate,
                "holding_amount": round(avg_price * total_qty),
                "stop_price": stop_price,
                "trailing_stop_price": trailing_stop_price,
                "atr": atr,
                "entry_slots": entry_slots,
                "staged_exit_info": staged_exit_info,
                "source": source,
                "quantity_mismatch": quantity_mismatch,
                "mismatch_warning": mismatch_warning,
            }

        return JsonResponse({
            "success": True,
            "data": data,
            "has_db_fallback": has_account_failure,
        })

    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=500)


@trading_status_router.get("/account-snapshots")
def get_account_snapshots(request, days: int = 90):
    """일별 계좌 잔고 스냅샷 조회 (최근 N일)"""
    try:
        user = get_authenticated_user(request)
        if not user:
            return JsonResponse({"error": "인증이 필요합니다."}, status=401)

        from datetime import timedelta
        cutoff = date_type.today() - timedelta(days=days)
        snapshots = DailyAccountSnapshot.objects.filter(
            user=user, date__gte=cutoff
        ).order_by("date")

        data = [
            {
                "date": s.date.isoformat(),
                "total_money": s.total_money,
                "stock_money": s.stock_money,
                "remain_money": s.remain_money,
                "stock_revenue": s.stock_revenue,
                "confirmed_capital": s.confirmed_capital,
            }
            for s in snapshots
        ]
        return JsonResponse({"success": True, "data": data})

    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=500)


@trading_status_router.get("/daily-realized-pnl")
def get_daily_realized_pnl(request, days: int = 90):
    """일자별 확정 손익 집계 (매도 체결 기준)"""
    try:
        user = get_authenticated_user(request)
        if not user:
            return JsonResponse({"error": "인증이 필요합니다."}, status=401)

        from datetime import timedelta, timezone, datetime
        from django.db.models import Sum, DateField
        from django.db.models.functions import Cast

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        rows = (
            TradeEntry.objects
            .filter(
                user=user,
                trade_type="SELL",
                status="FILLED",
                profit_loss__isnull=False,
                filled_at__gte=cutoff,
            )
            .annotate(trade_date=Cast("filled_at", output_field=DateField()))
            .values("trade_date")
            .annotate(daily_pnl=Sum("profit_loss"))
            .order_by("trade_date")
        )

        data = [
            {
                "date": row["trade_date"].isoformat(),
                "daily_pnl": int(row["daily_pnl"]),
            }
            for row in rows
        ]
        return JsonResponse({"success": True, "data": data})

    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=500)


@trading_status_router.post("/account-snapshots/save-today")
def save_today_snapshot(request):
    """오늘 계좌 잔고 스냅샷 저장 (스케줄러 또는 수동 호출)"""
    try:
        user = get_authenticated_user(request)
        if not user:
            return JsonResponse({"error": "인증이 필요합니다."}, status=401)

        from dolpha.kis.auth import KisCredentialError
        from dolpha.kis.credentials import credential_for_account
        from dolpha.kis.trade import GetBalance
        from dolpha.strategy_account import get_default_account

        account = get_default_account(user)
        if account is None:
            return JsonResponse({
                "success": False,
                "error": "등록된 KIS 계좌가 없습니다. 마이페이지에서 계좌를 먼저 등록하세요.",
            }, status=404)

        try:
            balance = GetBalance(credential_for_account(account))
        except KisCredentialError as e:
            return JsonResponse({"success": False, "error": str(e)}, status=400)

        snapshot, created = DailyAccountSnapshot.objects.update_or_create(
            user=user,
            date=date_type.today(),
            defaults={
                "total_money": int(balance.get("TotalMoney", 0)),
                "stock_money": int(balance.get("StockMoney", 0)),
                "remain_money": int(balance.get("RemainMoney", 0)),
                "stock_revenue": int(balance.get("StockRevenue", 0)),
                "confirmed_capital": int(balance.get("ConfirmedCapital", 0)),
            },
        )
        return JsonResponse({
            "success": True,
            "created": created,
            "date": snapshot.date.isoformat(),
            "balance": balance,
        })

    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=500)


@trading_status_router.post("/reconcile-positions")
def reconcile_positions(request):
    """
    KIS 실계좌와 DB 포지션을 대조하여 잘못 비활성화된 종목을 복구합니다.

    [복구 로직]
    - KIS 실계좌에 보유 중인 종목 중 is_active=False인 TradingConfig를 재활성화
    - CANCELLED 상태인 BUY TradeEntry를 FILLED로 복구
    - trailing_stop_peak_price가 None이면 매수 이후 OHLCV 고점으로 초기화
    """
    try:
        user = get_authenticated_user(request)
        if not user:
            return JsonResponse({"error": "인증이 필요합니다."}, status=401)

        from dolpha.kis.auth import KisCredentialError
        from dolpha.kis.credentials import credential_for_account
        from dolpha.kis.trade import GetMyStockList, GetCurrentPrice
        from dolpha.stockCommon import GetOhlcv, GetNowDateStr
        from dolpha.strategy_account import resolve_account

        # 설정마다 전략이 다르고 전략마다 계좌가 다를 수 있으므로,
        # "그 설정의 계좌"에서 조회한 보유 목록으로만 대조한다.
        # 계좌별로 한 번씩만 조회하도록 credential 캐시를 둔다.
        _credential_cache: dict[str, object] = {}
        _held_map_cache: dict[str, dict] = {}

        def _account_key_for(config: TradingConfig) -> str | None:
            try:
                account = resolve_account(user, config.strategy_type)
                credential = credential_for_account(account)
            except (KisCredentialError, ValueError):
                return None
            key = credential.token_cache_key
            _credential_cache[key] = credential
            return key

        def _held_map_for(account_key: str) -> dict:
            if account_key not in _held_map_cache:
                try:
                    stocks = GetMyStockList(_credential_cache[account_key])
                except Exception as e:
                    print(f"[복구] 계좌 보유 종목 조회 실패: {e}")
                    stocks = []
                _held_map_cache[account_key] = {s["StockCode"]: s for s in stocks}
            return _held_map_cache[account_key]

        recovered = []
        peak_fixed = []

        def _resolve_peak_price(
            stock_code: str, config: TradingConfig, held_map: dict, credential
        ) -> float | None:
            """
            매수 첫 체결일 이후 OHLCV High 최대값을 peak로 반환합니다.
            OHLCV 조회 실패 시 현재가 → KIS 평균단가 순으로 fallback합니다.
            """
            # 1순위: 매수 이후 OHLCV 고점 (가장 정확한 값)
            try:
                first_entry = (
                    TradeEntry.objects.filter(
                        trading_config=config,
                        trade_type="BUY",
                        status__in=["FILLED", "CANCELLED"],
                    )
                    .order_by("filled_at")
                    .first()
                )
                entry_date = first_entry.filled_at or first_entry.created_at
                if first_entry and entry_date:
                    start_date = entry_date.strftime("%Y%m%d")
                    end_date = GetNowDateStr("KRX", "BAR")
                    area = "KRX" if len(stock_code) == 6 and stock_code.isdigit() else "NYSE"
                    df = GetOhlcv(area, stock_code, start_date=start_date, end_date=end_date)
                    if df is not None and not df.empty and "high" in df.columns:
                        peak = float(df["high"].max())
                        if peak > 0:
                            return peak
            except Exception as e:
                print(f"[복구] OHLCV 고점 계산 실패 ({stock_code}): {e}")

            # 2순위: 현재가 (장 중이면 사용 가능)
            try:
                price = float(GetCurrentPrice(stock_code, credential))
                if price > 0:
                    return price
            except Exception:
                pass

            # 3순위: KIS 평균단가
            try:
                avg = float(held_map[stock_code].get("StockAvgPrice", 0))
                if avg > 0:
                    return avg
            except Exception:
                pass

            return None

        # ── Case 1: KIS에 보유 중이지만 DB에서 비활성화된 종목 복구
        #
        # 같은 종목에 비활성 설정이 여러 개 쌓여 있다(재진입할 때마다 새로 만들어진다).
        # 전부 되살리면 이미 정상 청산된 과거 포지션의 CANCELLED BUY 까지 FILLED 로
        # 부활해 장부 수량이 실제 보유량의 몇 배가 된다. 전략·종목당 '가장 최근 설정'
        # 하나만 복구 대상으로 삼는다.
        inactive_configs = TradingConfig.objects.filter(
            user=user, is_active=False
        ).order_by("-created_at")

        newest_by_position: dict[tuple[str, str], TradingConfig] = {}
        for config in inactive_configs:
            key = (config.strategy_type, config.stock_code)
            newest_by_position.setdefault(key, config)  # created_at 내림차순 → 첫 행이 최신

        skipped = []
        for config in newest_by_position.values():
            account_key = _account_key_for(config)
            if account_key is None:
                continue  # 계좌 미설정 — 대조 불가, 건너뜀
            held_map = _held_map_for(account_key)
            if config.stock_code not in held_map:
                continue  # KIS에 없으면 정상 비활성화 — 건너뜀

            # 되살릴 BUY 엔트리가 하나도 없으면 활성화하지 않는다.
            # 장부가 빈 채로 활성화하면 엔진이 '미진입'으로 보고 다시 매수해
            # 실제 보유량이 두 배가 된다. 사람이 수량·평단을 확인해 복구해야 한다.
            restorable = TradeEntry.objects.filter(
                user=user, trading_config=config, trade_type="BUY", status="CANCELLED"
            )
            if not restorable.exists():
                held_qty = int(held_map[config.stock_code].get("StockAmt", 0) or 0)
                skipped.append({
                    "stock_code": config.stock_code,
                    "stock_name": config.stock_name,
                    "account_qty": held_qty,
                    "reason": "되살릴 매수 기록이 없습니다 — 체결 기록 유실로 보이며 수동 복구가 필요합니다.",
                })
                print(
                    f"[복구] {config.stock_name} — 계좌 {held_qty}주 보유하나 복구할 BUY 엔트리 없음,"
                    " 활성화하지 않음(수동 확인 필요)"
                )
                continue

            # 복구할 장부 수량이 실제 보유량과 다르면 알린다(그대로 두면 과매도·과소매도)
            restore_qty = sum(e.filled_quantity or 0 for e in restorable)
            account_qty = int(held_map[config.stock_code].get("StockAmt", 0) or 0)
            if restore_qty != account_qty:
                print(
                    f"[복구] {config.stock_name} — 장부 복구 수량({restore_qty})과"
                    f" 계좌 수량({account_qty})이 다릅니다. 확인이 필요합니다."
                )

            # 1) is_active 복구
            config.is_active = True

            # 2) trailing_stop_peak_price 복구
            if config.trailing_stop_peak_price is None:
                config.trailing_stop_peak_price = _resolve_peak_price(
                    config.stock_code, config, held_map, _credential_cache[account_key]
                )

            config.save(update_fields=["is_active", "trailing_stop_peak_price"])

            # 3) CANCELLED BUY 엔트리 FILLED로 복구
            cancelled_count = restorable.update(status="FILLED")

            recovered.append({
                "stock_code": config.stock_code,
                "stock_name": config.stock_name,
                "trailing_stop_peak_price": config.trailing_stop_peak_price,
                "cancelled_entries_restored": cancelled_count,
                "account_qty": account_qty,
                "restored_qty": restore_qty,
            })
            print(f"[복구] {config.stock_name} — is_active 복구, peak={config.trailing_stop_peak_price}, BUY 엔트리 {cancelled_count}건 FILLED 복구")

        # ── Case 2: is_active=True이지만 고점이 None인 종목도 보정 (장 외 시간 등으로 미설정)
        active_no_peak = TradingConfig.objects.filter(
            user=user,
            is_active=True,
            trailing_stop_peak_price__isnull=True,
        )
        for config in active_no_peak:
            account_key = _account_key_for(config)
            if account_key is None:
                continue
            held_map = _held_map_for(account_key)
            if config.stock_code not in held_map:
                continue  # KIS에 없으면 건너뜀
            price = _resolve_peak_price(
                config.stock_code, config, held_map, _credential_cache[account_key]
            )
            if price is not None:
                config.trailing_stop_peak_price = price
                config.save(update_fields=["trailing_stop_peak_price"])
                peak_fixed.append({
                    "stock_code": config.stock_code,
                    "stock_name": config.stock_name,
                    "trailing_stop_peak_price": price,
                })
                print(f"[고점보정] {config.stock_name} — peak={price}")

        message = f"{len(recovered)}개 종목 복구, {len(peak_fixed)}개 고점 보정 완료"
        if skipped:
            message += f", {len(skipped)}개 종목은 수동 확인 필요"

        return JsonResponse({
            "success": True,
            "message": message,
            "recovered": recovered,
            "peak_fixed": peak_fixed,
            "needs_manual_review": skipped,
        })

    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=500)
