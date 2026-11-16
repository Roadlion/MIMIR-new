import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import datetime, date, timezone, timedelta

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


def test_thematic_detector_returns_17_tuple_with_activation_date():
    from backend.app.sentiment.thematic_detector import ThematicDetector

    det = ThematicDetector()
    ts = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
    spills = det.compute_spillovers(
        article_id=101,
        direct_impacts=[{"ticker": "CL=F", "sentiment_score": -0.8, "confidence": 0.9}],
        title="Strait of Hormuz shipping disruption escalates Middle East conflict",
        summary="Tankers avoid Strait of Hormuz amid rising Middle East tensions.",
        published_ts=ts,
    )
    assert len(spills) > 0
    for tup in spills:
        assert len(tup) == 17
        assert tup[16] == ts


def test_sentiment_processor_single_spillover_savepoint_breaking_alert_and_scoped_cleanup():
    from backend.app.pipeline import sentiment_processor

    mock_cur = MagicMock()
    mock_cur.rowcount = 1
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    mock_client = MagicMock()
    mock_client.score_articles_batch.return_value = {
        77: {
            "overall_sentiment": -0.9,
            "assets": [
                {
                    "asset_name": "Exxon Mobil",
                    "asset_category": "EQUITY",
                    "sub_category": "ENERGY",
                    "country": "US",
                    "region": "NA",
                    "sentiment_score": -0.9,
                    "confidence": 0.9,
                    "direction": "bearish",
                    "magnitude": "HIGH",
                    "reasoning": "Major Middle East war supply disruption",
                    "policy_signal": None,
                }
            ],
        }
    }

    mock_engine = MagicMock()
    mock_engine.run.return_value = [
        (77, "Chevron", "EQUITY", "ENERGY", "US", "NA", -0.5, 0.7, "bearish", "MEDIUM", "Spillover", "CVX", None, True, 77, "XOM", datetime.now(timezone.utc))
    ]
    mock_detector = MagicMock()
    mock_detector.compute_spillovers.return_value = [
        (77, "Occidental", "EQUITY", "ENERGY", None, None, -0.3, 0.3, "bearish", "MEDIUM", "Theme", "OXY", None, True, 77, "theme:war_middle_east", datetime.now(timezone.utc))
    ]

    # Force execute_values to succeed on direct impacts and raise on spillover batch
    exec_vals_calls = []

    def fake_execute_values(cur, sql, rows):
        exec_vals_calls.append(len(rows))
        if len(exec_vals_calls) == 2:
            raise RuntimeError("Simulated spillover insert error")

    with patch.object(sentiment_processor, "DeepSeekSentiment", return_value=mock_client), \
         patch.object(sentiment_processor, "get_db_connection", return_value=mock_conn), \
         patch.object(sentiment_processor, "resolve_ticker", return_value=("XOM", "EQUITY")), \
         patch.object(sentiment_processor, "resolve_country_code", return_value="US"), \
         patch.object(sentiment_processor, "resolve_region", return_value="NA"), \
         patch("backend.app.sentiment.supply_chain_mapper.discover_llm_supply_chain", return_value=0), \
         patch.object(sentiment_processor, "_get_spillover_engine", return_value=mock_engine), \
         patch.object(sentiment_processor, "_get_thematic_detector", return_value=mock_detector), \
         patch.object(sentiment_processor, "execute_values", side_effect=fake_execute_values), \
         patch.object(sentiment_processor, "_RECENT_BREAKING_ALERTS", {}), \
         patch("backend.app.services.discord_notifier.send_global_breaking_alert", return_value=True) as mock_break:

        res = sentiment_processor.process_article_batch([(77, "Major war strike disrupts shipping", "Critical escalation")])
        # SpilloverEngine.run called ONLY ONCE per article
        mock_engine.run.assert_called_once()
        # Breaking alert triggered on extreme impact
        mock_break.assert_called_once()
        # Spillover error used SAVEPOINT / ROLLBACK TO SAVEPOINT and still marked article 'scored'
        sqls = [str(c.args[0]) for c in mock_cur.execute.call_args_list]
        assert any("SAVEPOINT sp_spillover" in s for s in sqls)
        assert any("ROLLBACK TO SAVEPOINT sp_spillover" in s for s in sqls)
        assert any("SET scoring_status = 'scored'" in s for s in sqls)
        assert not any("SET scoring_status = 'pending'" in s for s in sqls)
        assert res >= 0

    # Test process_unscored_articles scopes cleanup UPDATEs to article_id = ANY(%s)
    mock_cur_u = MagicMock()
    mock_cur_u.fetchall.return_value = [(10, "Nvidia Q3 earnings beat", "Strong datacenter revenue")]
    mock_conn_u = MagicMock()
    mock_conn_u.cursor.return_value = mock_cur_u

    mock_cur_clean = MagicMock()
    mock_conn_clean = MagicMock()
    mock_conn_clean.cursor.return_value = mock_cur_clean

    with patch.object(sentiment_processor, "get_db_connection", side_effect=[mock_conn_u, mock_conn_clean]), \
         patch("backend.app.sentiment.pre_scoring_filter.filter_and_deduplicate_batch", return_value=([{"id": 10, "title": "Nvidia Q3 earnings beat", "summary": "Strong datacenter revenue"}], [], [])), \
         patch.object(sentiment_processor, "process_article_batch", return_value=2):
        total = sentiment_processor.process_unscored_articles(batch_size=5, max_workers=1)
        assert total == 2
        clean_sqls = [c.args[0] for c in mock_cur_clean.execute.call_args_list]
        assert len(clean_sqls) == 2
        assert all("article_id = ANY(%s)" in s for s in clean_sqls)


def test_sector_rotation_executes_sentiment_sql_and_uses_20_trading_days():
    from backend.app.services import sector_rotation_service

    base_d = date(2026, 9, 1)
    price_rows = []
    # 30 trading days: first 10 days flat (100), last 20 days rally for XLK (100 -> 120) vs SPY (100 -> 105)
    for i in range(30):
        d = base_d + timedelta(days=i)
        spy_p = 100.0 if i < 10 else 100.0 + (i - 10) * 0.25
        xlk_p = 100.0 if i < 10 else 100.0 + (i - 10) * 1.0
        price_rows.append(("SPY", d, spy_p, spy_p + 1, spy_p - 1, spy_p, 1000000.0))
        price_rows.append(("XLK", d, xlk_p, xlk_p + 1, xlk_p - 1, xlk_p, 1000000.0))

    sent_rows = [("TECHNOLOGY", 0.65, 12)]

    mock_cur = MagicMock()
    mock_cur.fetchall.side_effect = [price_rows, sent_rows]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch.dict(sector_rotation_service._MATRIX_CACHE, {"data": None, "ts": 0}):
        matrix = sector_rotation_service.get_sector_rotation_matrix(conn=mock_conn)
    assert mock_cur.execute.call_count == 2
    assert "mimir_sentiment_impacts" in mock_cur.execute.call_args_list[1].args[0]

    xlk = next(s for s in matrix["sectors"] if s["ticker"] == "XLK")
    assert xlk["avg_sentiment_7d"] == 0.65
    assert xlk["sentiment_article_count"] == 12
    assert xlk["return_20d_pct"] == 19.0


def test_copilot_allocator_uses_sector_name_key():
    from backend.app.services import copilot_allocator

    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        (5000.0, 10000.0),  # SELECT dry_powder, total_budget in record_user_buy
        (101,),             # INSERT INTO mimir_user_positions RETURNING id
    ]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    portfolio_state = {
        "total_equity": 10000.0,
        "dry_powder": 5000.0,
        "max_sector_pct": 25.0,
        "max_position_pct": 10.0,
        "risk_per_trade_pct": 1.0,
        "open_positions": [],
        "sector_breakdown": {"Technology": 500.0},
    }

    with patch("backend.app.services.copilot_allocator.get_ticker_sector_tailwinds", return_value={"sector_name": "Technology"}), \
         patch.object(copilot_allocator, "get_user_portfolio_state", return_value=portfolio_state):
        eval_res = copilot_allocator.evaluate_signal_for_user(
            user={"id": 1},
            signal={"ticker": "NVDA", "trigger_price": 100.0, "stop_loss": 95.0, "target_price": 115.0},
            conn=mock_conn,
        )
        assert eval_res["approved"] is True
        assert eval_res["sector"] == "Technology"

        buy_res = copilot_allocator.record_user_buy(
            user_id=1, ticker="NVDA", shares=5.0, entry_price=100.0, stop_loss=95.0, conn=mock_conn
        )
        assert buy_res["success"] is True
        insert_pos_call = [c for c in mock_cur.execute.call_args_list if "mimir_user_positions" in c.args[0]][0]
        assert insert_pos_call.args[1][8] == "Technology"


def test_deepseek_sec_8k_and_central_bank_aliases_edgar_and_niche_xml():
    from backend.app.sentiment.deepseek_client import DeepSeekSentiment
    from backend.app.scrapers.edgar_scraper import _extract_item_numbers
    from backend.app.scrapers import niche_sources

    client = DeepSeekSentiment()
    assert client.is_high_signal_catalyst(
        "8-K [Item 1.01 - Material Definitive Agreement]: Acme Corp signs deal",
        "Filing summary",
    )

    validated = client._validate_assets([
        {
            "asset_name": "Fed",
            "asset_category": "CURRENCY",
            "sentiment_score": 0.4,
            "confidence": 0.9,
            "direction": "bullish",
            "magnitude": "HIGH",
            "reasoning": "Dovish hold",
            "policy_signal": "DOVISH",
        },
        {
            "asset_name": "Bank of Japan",
            "asset_category": "CURRENCY",
            "sentiment_score": -0.3,
            "confidence": 0.8,
            "direction": "bearish",
            "magnitude": "MEDIUM",
            "reasoning": "Hawkish hike hint",
            "policy_signal": "HAWKISH",
        },
    ])
    assert validated[0]["policy_signal"] == "DOVISH"
    assert validated[1]["policy_signal"] == "HAWKISH"

    # EDGAR item parser should extract Item 1.01 and ignore file sizes like "8.01 KB"
    items = _extract_item_numbers("8-K - Acme Corp", "Item 1.01 Material Definitive Agreement (Size: 8.01 KB)")
    assert "1.01" in items
    assert "8.01" not in items

    # Niche RSS parser preserves XML entities (&quot;, &lt;) and returns [] when offline (allow_mock=False)
    xml_body = """<?xml version="1.0" encoding="UTF-8"?>
    <rss><channel><item>
        <title>Oil &amp; Gas &quot;Surge&quot; &nbsp;Report</title>
        <description>Supply tight &lt;update&gt;</description>
        <pubDate>Mon, 16 Nov 2026 10:00:00 GMT</pubDate>
    </item></channel></rss>"""
    mock_resp = MagicMock()
    mock_resp.text = xml_body
    mock_resp.raise_for_status.return_value = None
    with patch("backend.app.scrapers.niche_sources.requests.get", return_value=mock_resp):
        parsed = niche_sources.fetch_rss("https://example.com/rss", "energy")
        assert len(parsed) == 1
        assert "Oil & Gas" in parsed[0]["title"]
        assert "Surge" in parsed[0]["title"]

    with patch.object(niche_sources, "fetch_rss", return_value=[]), \
         patch.object(niche_sources, "fetch_weather_api", return_value=[]):
        assert niche_sources.scrape_niche_articles(sample_size=5, allow_mock=False) == []
        assert len(niche_sources.scrape_niche_articles(sample_size=5, allow_mock=True)) > 0
