import pandas as pd
import pytest
from tests.test_cache_boundary_r2 import Market, make, hold, quote, acts, STEP, private

def test_control_fresh_quote_can_close_a_held_position(tmp_path):
    m=Market(i=400); px=m.close()
    t=make(tmp_path,m,quote_fn=quote(px*.9)); hold(t,px)
    assert acts(t.step(["SYN"]))==["SELL"]

def test_regression_processed_cursor_never_moves_back(tmp_path):
    m=Market(i=400);t=make(tmp_path,m,quote_fn=quote(m.close()));hold(t,m.close())
    t.step(["SYN"]); newest=int(m.df.created_at.iloc[400])
    old=Market(i=399,age_ms=STEP+2000);t.data_fn,t.now_fn=old.klines,old.now
    t.step(["SYN"])
    assert t.ledger["last_bar"]["SYN"]==newest

@pytest.mark.parametrize("bad",["nullable_missing","duplicate_column"])
def test_regression_unusable_time_preserves_fresh_quote_risk_exit(tmp_path,bad):
    m=Market(i=400);px=m.close();clock=m.now()
    df=m.klines("SYN","5m",400)
    if bad=="nullable_missing":
        df["created_at"]=df.created_at.astype("Int64")
        df.loc[df.index[-1],"created_at"]=pd.NA
    else:
        df=pd.concat([df,df[["created_at"]]],axis=1)
    t=make(tmp_path,m,data_fn=lambda *a:df,now_fn=lambda:clock,quote_fn=quote(px*.9));hold(t,px)
    prev=int(m.df.created_at.iloc[399]);t.ledger["last_bar"]["SYN"]=prev;t.save()
    out=t.step(["SYN"])
    assert acts(out)==["SELL"],out
    assert out[0]["reason"]=="stop_loss" and t.ledger["last_bar"]["SYN"]==prev
