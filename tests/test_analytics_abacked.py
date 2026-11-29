"""Synthetic analytical contracts; MySQL checks opt in to loopback test DBs."""

from datetime import date
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from amlop_ca1 import analytics_abacked as analytics, db


def sample():
    return pd.DataFrame({"country_code":["MY","PH","MY"],"segment":["cash","card","unknown"],
        "orders":[40,10,3],"labelled_orders":[20,5,0],"fraud_orders":[5,0,0],
        "fraud_order_value_sgd":[100.,0.,0.],"labelled_value_sgd":[400.,100.,0.]})


def test_rates_use_labels_and_expose_uncertainty_without_mutation():
    frame=sample(); original=frame.copy(deep=True)
    result=analytics.enrich(frame)
    assert result.fraud_rate_pct.iloc[0]==25
    assert result.label_coverage_pct.iloc[0]==50
    assert result.rate_ci_low_pct.iloc[0]<25<result.rate_ci_high_pct.iloc[0]
    assert np.isnan(result.fraud_rate_pct.iloc[2])
    assert result.small_sample.tolist()==[False,True,True]
    pd.testing.assert_frame_equal(frame,original)


@pytest.mark.parametrize("days",[0,-1,3651,True,"20"])
def test_invalid_windows_fail_before_queries(days):
    with pytest.raises(ValueError,match="days"):
        analytics.window(date(2023,1,10),days)


def test_window_is_inclusive_of_requested_as_of_day():
    assert analytics.window("2023-01-10",7)==(date(2023,1,4),date(2023,1,11))


def test_impossible_counts_fail_instead_of_creating_misleading_rates():
    frame=sample();frame.loc[0,"fraud_orders"]=21
    with pytest.raises(ValueError,match="counts"):
        analytics.enrich(frame)


def test_query_contracts_use_bound_values_and_composite_keys():
    for query in analytics.QUERIES.values():
        assert "l.country_code=o.country_code AND l.order_id=o.order_id" in query
        assert query.count("%s")==2
        assert "LEFT JOIN labels" in query
        assert "COUNT(l.is_fraud)" in query


def test_empty_window_report_is_readable_and_honest(tmp_path):
    empty=analytics.enrich(sample().iloc[:0])
    tables={name:empty for name in analytics.QUERIES}
    path=analytics.render_report(tables,{"window_start":"2023-01-01"},tmp_path,source="Synthetic local validation")
    text=Path(path).read_text(encoding="utf-8")
    assert "Synthetic local validation" in text
    assert "No dated orders" in text
    assert "not causal" in text
    assert len(list(tmp_path.glob("*.png")))==3
    assert len(list(tmp_path.glob("*.csv")))==3


def test_failure_rolls_back_and_never_masks_the_error():
    class Broken:
        rolled_back=False
        def cursor(self):raise OSError("synthetic connection failure")
        def rollback(self):self.rolled_back=True
    connection=Broken()
    with pytest.raises(OSError,match="synthetic"):
        analytics.read_analyses(connection)
    assert connection.rolled_back


def test_weekly_interpretation_uses_adjacent_weeks_not_missing_intervals():
    frame=pd.DataFrame({"country_code":["MY"]*3,"segment":["2023-01-02","2023-01-09","2023-01-23"],
        "orders":[100]*3,"labelled_orders":[100]*3,"fraud_orders":[10,20,90],
        "fraud_order_value_sgd":[100.]*3,"labelled_value_sgd":[1000.]*3})
    note=analytics.findings("weekly_trends",analytics.enrich(frame))
    assert "No adjacent weeks" in note


def test_all_unlabelled_report_does_not_invent_zero_fraud_rates(tmp_path):
    frame=sample().iloc[[2]].copy()
    tables={}
    for name in analytics.QUERIES:
        part=frame.copy()
        part["segment"]="2023-01-02" if name=="weekly_trends" else "zero"
        tables[name]=analytics.enrich(part)
    path=analytics.render_report(tables,{},tmp_path,source="Synthetic unlabelled data")
    assert "Every segment has fewer than 20 labelled orders" in Path(path).read_text()


@pytest.fixture
def mysql():
    original=os.environ.get("MYSQL_TEST_DATABASE")
    if not original:
        pytest.skip("Set MYSQL_TEST_* for an isolated local analytical SQL check")
    name=original+"_analytics"
    if not name.startswith("test_amlop_") or not name.replace("_","").isalnum() or len(name)>64:
        pytest.fail("Disposable database must be named test_amlop_*")
    host=os.environ.get("MYSQL_TEST_HOST","127.0.0.1")
    if host not in ("127.0.0.1","localhost","::1"):
        pytest.fail("Local analytical tests never connect to RDS")
    import pymysql
    connection=pymysql.connect(host=host,port=int(os.environ.get("MYSQL_TEST_PORT","3306")),
        user=os.environ["MYSQL_TEST_USER"],password=os.environ.get("MYSQL_TEST_PASSWORD",""),autocommit=False)
    created=False
    try:
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin")
            created=True
            cursor.execute(f"USE `{name}`")
        db.apply_schema(connection)
        with connection.cursor() as cursor:
            batch="00000000-0000-0000-0000-000000000001"
            cursor.execute("INSERT INTO ingestion_batches (batch_id,manifest_sha256,batch_suffix) VALUES (%s,%s,'analytics')",(batch,"a"*64))
            for country in ("MY","PH"):
                cursor.execute("INSERT INTO customers (country_code,customer_id,batch_id) VALUES (%s,'c1',%s)",(country,batch))
            rows=[("MY","1",10.,"cash","2023-01-01",1),
                  ("MY","2",20.,"card","2023-01-02",0),
                  ("PH","1",80.,"cash","2023-01-02",0),
                  ("MY","3",0.,"cash","2023-01-09",None),
                  ("PH","2",250.,"card","2023-01-09",1),
                  ("MY","4",100.,"card",None,1)]
            for country,oid,value,payment,day,target in rows:
                cursor.execute("INSERT INTO orders (country_code,order_id,order_value,num_items_ordered,payment_method,order_date,batch_id) VALUES (%s,%s,%s,1,%s,%s,%s)",(country,oid,value,payment,day,batch))
                if target is not None:
                    cursor.execute("INSERT INTO labels VALUES (%s,%s,'c1',%s,%s)",(country,oid,target,batch))
        connection.commit()
        yield connection
    finally:
        connection.rollback()
        if created:
            with connection.cursor() as cursor:
                cursor.execute(f"DROP DATABASE IF EXISTS `{name}`")
        connection.close()


def test_actual_mysql_queries_respect_labels_composite_keys_and_undated_rows(mysql):
    tables,metadata=analytics.read_analyses(mysql,days=14)
    assert metadata["undated_orders_excluded"]==1
    assert metadata["window_end_exclusive"]=="2023-01-10"
    for table in tables.values():
        assert table.orders.sum()==5
        assert table.labelled_orders.sum()==4
        assert table.fraud_orders.sum()==2
        assert table.fraud_order_value_sgd.sum()==260
    cash=tables["payment_exposure"]
    assert cash.loc[(cash.country_code=="MY")&(cash.segment=="cash"),"fraud_rate_pct"].iloc[0]==100
    assert cash.loc[(cash.country_code=="PH")&(cash.segment=="cash"),"fraud_rate_pct"].iloc[0]==0


def test_queries_refresh_on_each_invocation(mysql):
    before,_=analytics.read_analyses(mysql,14)
    with mysql.cursor() as cursor:
        cursor.execute("UPDATE labels SET is_fraud=1 WHERE country_code='MY' AND order_id='2'")
    mysql.commit()
    after,_=analytics.read_analyses(mysql,14)
    assert after["payment_exposure"].fraud_orders.sum()==before["payment_exposure"].fraud_orders.sum()+1
