# tests/test_sentiment_lock_retry.py
import unittest
from unittest.mock import MagicMock, patch

import psycopg2

from backend.app.pipeline import sentiment_processor


class TestSentimentLockRetry(unittest.TestCase):
    def test_get_status_counts_retries_on_lock_not_available(self):
        mock_cur_fail = MagicMock()
        mock_cur_fail.execute.side_effect = psycopg2.errors.LockNotAvailable("canceling statement due to lock timeout")
        mock_conn_fail = MagicMock()
        mock_conn_fail.cursor.return_value = mock_cur_fail

        mock_cur_ok = MagicMock()
        mock_cur_ok.fetchall.return_value = [("pending", 12), ("scored", 340)]
        mock_conn_ok = MagicMock()
        mock_conn_ok.cursor.return_value = mock_cur_ok

        with patch.object(sentiment_processor, "get_db_connection", side_effect=[mock_conn_fail, mock_conn_ok]), \
             patch.object(sentiment_processor.time, "sleep") as mock_sleep:
            counts = sentiment_processor.get_status_counts()

        self.assertEqual(counts, {"pending": 12, "scored": 340})
        mock_sleep.assert_called_once()
        mock_conn_fail.close.assert_called_once()
        mock_conn_ok.commit.assert_called_once()
        mock_conn_ok.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
