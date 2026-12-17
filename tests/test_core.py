from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from direction_core.model import training, ridge, transform
from account_rules.engine import finance_room, at_head
from account_rules.reference import equity_metrics, fee
from account_evaluation.ledger_oracle import gradient, reconcile_day
from continuous_execution.fees import schedules, settlement_message_fee
from continuous_execution.fee_engine import simulate
from evaluation_core.metric_oracle import completed_cohort
from physical_execution.execution import ENTER, EXIT, legal
from physical_execution.economics import integer_hedge
from rolling_models.prefix_oracle import verify_members
from joint_planning.engine import A, SIGN, EQUITY


def test_training_embargo():
    dates = pd.bdate_range('2023-01-02', periods=5)
    f = pd.DataFrame({'day':[0,0,1,2,4,1], 'maturity':[2,3,4,2,1,1],
                      'available':[True,True,True,True,True,False], 'y':[1.]*6})
    take, _ = training(f, dates, 4, 12)
    assert take.tolist() == [True, False, False, True, False, False]
    with pytest.raises(ValueError):
        verify_members([('immature', 1, 3, True)], 4, 0)


def test_ridge_and_scaling():
    x = np.array([[0.], [1.], [2.]])
    y = np.array([2., 4., 6.])
    assert ridge(x, y, np.array([[1.]]), .01)[0] == pytest.approx(4.)
    a, b = transform(np.ones((3, 1)), np.array([[10.]]))
    assert np.isfinite(a).all() and b[0, 0] == 0


def test_finance_and_fifo():
    free = finance_room(6e6, 4e5, 1e5, np.array([2e5,2e5]), np.array([5e4,5e4]), 0, .65, False, .2)
    assert free == pytest.approx(530000.)
    plan = np.zeros((2, 17)); plan[:, A:A+2] = 8; plan[:, SIGN] = 1
    opened = np.array([[1,0],[1,0]]); closed = np.zeros_like(opened)
    sequence = np.array([[[20],[0]],[[10],[0]]]); active = np.array([0,1])
    assert not at_head(active, 2, 0, 0, 8, 1, plan, opened, closed, sequence)
    assert at_head(active, 2, 1, 0, 8, 1, plan, opened, closed, sequence)


def test_fee_boundaries_and_oracle():
    rate, delivery = schedules(['2023-03-17','2023-03-20','2025-01-02'], high_frequency=False)
    assert rate.tolist() == [3.45,2.30,2.30]
    assert delivery.tolist() == [.5,.5,.5]
    day = int(np.datetime64('2026-06-01','D').astype(int))
    assert settlement_message_fee(day,4001,0) == gradient('2026-06-01',4001,0) == 4006
    assert fee(4000, 1, 300)[1] == 60


def test_period_and_accounting():
    days = ['2023-01-03','2023-01-04']
    assert equity_metrics(days, [110.,99.], days, 100.)['daily_mdd'] == pytest.approx(.1)
    assert completed_cohort([(1,239,241,10.)],1,1)['entered_before_period'] == 1
    assert reconcile_day(100., 108., 10., 1., 0., 1., 0., 0., [8.], [8.]) == dict(equity=0., products=0., mechanisms=0.)
    with pytest.raises(ValueError):
        reconcile_day(100., 109., 10., 1., 0., 1., 0., 0., [8.], [8.])


def test_integer_hedge_and_legal_bar():
    a,b,v = integer_hedge(np.array([200.]),np.array([100.]),np.array([1.]),1)
    assert (a[0],b[0],v[0]) == (1,2,True)
    assert legal(np.array([100.,101.,99.,100.,100.]))
    assert not legal(np.array([100.,101.,99.,100.,0.]))


def test_original_execution_kernel_on_synthetic_market():
    # One artificial IF contract, one long intent after bar 0, 1 lot capacity/bar.
    # All prices and volume here are invented solely to exercise the kernel.
    day = int(np.datetime64('2023-04-03','D').astype(int))
    px = 4000. + .2*np.arange(240)
    quotes = np.column_stack((px,px+.2,px-.2,px,np.full(240,100.)))
    plan = np.array([[1,5,0,0,0,0,1,1,0,2,0,6,3,1200000,0,0,1]], dtype=float)
    args = (plan,quotes,np.array([0]),np.array([0,240]),np.array([day+30]),np.array([day]),
            np.array([2.3]),np.array([300.,300.,200.,200.]),0,6e6,100,.65,.18,1.05,False,
            np.array([0]),np.array([0]),np.array([4000.]),np.full((1,4),.001),np.eye(4)[None,:,:],
            .005,.2,False,0,0,.2,0,True,True,np.array([np.nan]),np.array([.5]),.5)
    tape, ledger, _, journal, pending, *_ = simulate(*args)
    entry = journal[journal[:,3] == ENTER]
    exit_ = journal[journal[:,3] == EXIT]
    assert len(tape) == 240 and entry[:,4].sum() == exit_[:,4].sum() == 2
    assert entry[:,1].min() >= 1 and (entry[:,4] <= 1).all()
    assert not pending.any()
    assert tape[-1,EQUITY] - 6e6 == pytest.approx(ledger[:,:,0].sum()-ledger[:,:,1:].sum(), abs=1e-7)
