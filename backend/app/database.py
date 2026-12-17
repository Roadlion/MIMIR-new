# backend/app/database.py
import time
import threading
import psycopg2
from psycopg2 import extensions as pg_extensions
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool, PoolError
from .config import get_settings

settings = get_settings()

_pool = None
_dict_pool = None
_pool_lock = threading.Lock()


class _PoolProxy:
    """Wraps a psycopg2 connection so .close() returns it to the pool instead of destroying it."""

    def __init__(self, conn, pool):
        self.__dict__['_conn'] = conn
        self.__dict__['_pool'] = pool
        self.__dict__['_is_closed'] = False

    def __getattr__(self, name):
        conn = self.__dict__.get('_conn')
        if not conn or self.__dict__.get('_is_closed'):
            raise psycopg2.InterfaceError("connection already closed")
        return getattr(conn, name)

    def __setattr__(self, name, value):
        if name in ('_conn', '_pool', '_is_closed'):
            self.__dict__[name] = value
        else:
            conn = self.__dict__.get('_conn')
            if not conn or self.__dict__.get('_is_closed'):
                raise psycopg2.InterfaceError("connection already closed")
            setattr(conn, name, value)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        # Idempotent: ensure close() can only ever run once per checkout
        if self.__dict__.get('_is_closed'):
            return
        self.__dict__['_is_closed'] = True
        conn = self.__dict__.get('_conn')
        pool = self.__dict__.get('_pool')
        if conn is not None and pool is not None:
            try:
                if not conn.closed:
                    try:
                        if conn.get_transaction_status() != pg_extensions.TRANSACTION_STATUS_IDLE:
                            conn.rollback()
                    except Exception:
                        pass
                    pool.putconn(conn)
                else:
                    pool.putconn(conn, close=True)
            except Exception:
                try:
                    pool.putconn(conn, close=True)
                except Exception:
                    pass


def _get_pool():
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadedConnectionPool(
                    minconn=2,
                    maxconn=15,
                    host=settings.db_host,
                    port=settings.db_port,
                    dbname=settings.db_name,
                    user=settings.db_user,
                    password=settings.db_password,
                    connect_timeout=3,
                    options="-c statement_timeout=30000 -c lock_timeout=5000 -c idle_in_transaction_session_timeout=60000",
                )
    return _pool


def _get_dict_pool():
    global _dict_pool
    if _dict_pool is None:
        with _pool_lock:
            if _dict_pool is None:
                _dict_pool = ThreadedConnectionPool(
                    minconn=2,
                    maxconn=15,
                    host=settings.db_host,
                    port=settings.db_port,
                    dbname=settings.db_name,
                    user=settings.db_user,
                    password=settings.db_password,
                    connect_timeout=3,
                    cursor_factory=RealDictCursor,
                    options="-c statement_timeout=30000 -c lock_timeout=5000 -c idle_in_transaction_session_timeout=60000",
                )
    return _dict_pool


def _checkout_from_pool(pool):
    """Checkout a connection from the pool with bounded retry if temporarily exhausted."""
    deadline = time.monotonic() + 8.0
    last_err = None
    while True:
        try:
            conn = pool.getconn()
            while conn.closed:
                try:
                    pool.putconn(conn, close=True)
                except Exception:
                    pass
                conn = pool.getconn()
            try:
                if conn.get_transaction_status() != pg_extensions.TRANSACTION_STATUS_IDLE:
                    conn.rollback()
            except Exception:
                pass
            return _PoolProxy(conn, pool)
        except PoolError as err:
            last_err = err
            if time.monotonic() >= deadline:
                raise last_err
            time.sleep(0.05)


def get_db_connection():
    """Get a healthy connection from the pool. Call conn.close() or use `with get_db_connection() as conn:` to return it."""
    return _checkout_from_pool(_get_pool())


def get_db_connection_dict():
    """Get a healthy RealDictCursor connection from the pool. Call conn.close() or use `with get_db_connection_dict() as conn:` to return it."""
    return _checkout_from_pool(_get_dict_pool())
