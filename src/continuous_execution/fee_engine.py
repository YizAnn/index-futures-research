'Frozen G matching with an additional same-session exchange cash posting.'
from joint_planning.engine import A
from joint_planning.engine import ACTIVE
from joint_planning.engine import ADMIT
from joint_planning.engine import AVAILABLE
from joint_planning.engine import BETA
from physical_execution.execution import CANCEL
from joint_planning.engine import CASH
from joint_planning.engine import CLOSED
from joint_planning.engine import DELAY
from joint_planning.engine import DUE
from joint_planning.engine import E
from physical_execution.execution import ENTER
from joint_planning.engine import EQUITY
from physical_execution.execution import EXIT
from joint_planning.engine import FIFO_DELAY
from joint_planning.engine import FINISH
from joint_planning.engine import FULL
from joint_planning.engine import LEAD
from joint_planning.engine import LOCK_DELAY
from joint_planning.engine import MARK_DRAWDOWN
from joint_planning.engine import MATCHED
from continuous_execution.fees import MESSAGE_START
from joint_planning.engine import N1
from joint_planning.engine import NO_FILL
from joint_planning.engine import OPENED
from joint_planning.engine import OVERLAP
from joint_planning.engine import PARTIAL
from joint_planning.engine import REASON
from joint_planning.engine import RESIDUAL
from joint_planning.engine import ROLLBACK
from joint_planning.engine import S1
from joint_planning.engine import SIGN
from physical_execution.execution import SUBMIT
from physical_execution.execution import TRIM
from joint_planning.engine import TTL
from joint_planning.engine import U1
from joint_planning.engine import U2
from joint_planning.engine import UNITS
from joint_planning.engine import WRONG_BARS
from joint_planning.engine import WRONG_LOTS
from joint_planning.engine import WRONG_NIGHT
from joint_planning.engine import WRONG_VALUE
from joint_planning.engine import action_log
from settlement_core.engine import append
from account_rules.engine import append_active
from account_rules.engine import at_head
from joint_planning.engine import fifo_limit
from account_rules.engine import fill_order
from account_rules.engine import finance_room
from numba import njit
import numpy as np
from joint_planning.engine import paired
from account_rules.engine import projected_risk
from joint_planning.engine import quote_index
from joint_planning.engine import refresh_mark
from continuous_execution.fees import settlement_message_fee


UNSEEN,ACCEPTED,BUSY,RISK_REJECT,CASH_REJECT=range(5)


DELIVERY_CLOSED, DELIVERY_OPEN, EXPIRED_ORDER = 9, 10, 11


ENTRY_SUBMIT, ENTRY_TTL, EXIT_SUBMIT, EXIT_RETRY, EXIT_SESSION, EXIT_FIFO = range(6)


@njit(cache=True,nogil=True)
def simulate(plans,quotes,starts,offsets,expiry,days,rates,mult,begin,capital,div,
             budget,margin_rate,reserve_factor,no_lock,mech,slot_dec,dec_close,sigma,cov,target,
             w,share,priority,risk_mode,tick,wait,oldest,venue,price,delivery_bp,broker_bp):
    count=len(plans)
    end=len(days)*240
    width=1
    for i in range(count):
        width=max(width,int(max(plans[i,U1],plans[i,U2])*plans[i,UNITS]))
    tape=np.zeros((end-begin*240,12))
    ledger=np.zeros((len(days)-begin,4,5))
    result=np.zeros((count,13))
    result[:,ADMIT:FINISH+1]=-1
    journal=np.empty((max(32,count*12),11))
    ptr=0
    cash_rows=np.empty((32,15))
    order_void=np.empty((32,8))
    message_rows=np.empty((max(32,count*12),11))
    delivery_count=void_count=message_count=0
    delivered=np.zeros(count,np.int64)
    force_exit=np.zeros(count,np.bool_)
    eod_before=np.zeros((len(days)-begin,12))
    eod_changed=np.zeros(len(days)-begin,np.bool_)
    after_delivery=np.zeros(count,np.bool_)
    delivery_gate=np.zeros((count,2),np.int64)
    exchange_message=np.zeros((len(days)-begin,len(expiry),3))
    message_pre=np.zeros(len(days)-begin)
    filled_entry=np.full((count,2),-1,np.int64)
    filled_exit=np.full((count,2),-1,np.int64)
    failure=np.empty((0,2),np.int64)
    end_written=end-begin*240
    p0=np.zeros((count,2,width))
    times=np.zeros((count,2,width),np.int64)
    sequence=np.full((count,2,width),-1,np.int64)
    next_lot=0
    fee_day=np.zeros((len(expiry),2),np.int64)
    mark=np.zeros((count,2))
    pos=np.zeros((count,2),np.int64)
    opened=np.zeros_like(pos)
    closed=np.zeros_like(pos)
    trim=np.zeros_like(pos)
    submitted=np.zeros_like(pos)
    reorder=np.zeros_like(pos)
    limit=np.zeros_like(pos)
    units=np.zeros((count,2),np.int64)
    leading_exit=np.full(count,-1)
    opened_prev=np.zeros(count,np.int64)
    opened_lag=np.zeros(count,np.int64)
    reserves=np.zeros((count,2))
    active=np.empty(count,np.int64)
    ids=np.empty((count,2),np.int64)
    direction=np.zeros(len(expiry),np.int64)
    touched=np.full(len(expiry),-1,np.int64)
    volume=np.zeros(len(expiry),np.int64)
    longs=np.zeros(len(expiry),np.int64)
    shorts=np.zeros(len(expiry),np.int64)
    balance=capital
    peak=capital
    f1_rows=np.flatnonzero(mech==0)
    c_rows=np.flatnonzero(mech==1)
    f1_next=c_next=0
    n=0
    admitted=np.zeros((count,11))
    drift=np.zeros(end-begin*240,np.int8)
    sleeve_use=np.zeros((end-begin*240,4))
    last_flat=np.full(4,-1,np.int64)
    risk_target=target*(w if risk_mode==1 else 1.)
    tie=max(2*count+2,2)
    for t in range(begin*240,end):
        d=t//240
        day=d-begin
        if venue and t%240==0:
            fee_day[:]=0
        i0=t-begin*240
        if (n==0 and f1_next==len(f1_rows) and c_next==len(c_rows) and
                (days[d]<MESSAGE_START or not exchange_message[day,:,0].any())):
            tape[i0:,EQUITY]=balance
            tape[i0:,AVAILABLE]=balance
            tape[i0:,MARK_DRAWDOWN]=balance/peak-1
            break
        used=0.
        reserved=0.
        used_m=np.zeros(2)
        reserved_m=np.zeros(2)
        for ix in range(n):
            i=active[ix]
            opened_lag[i]=opened_prev[i]
            opened_prev[i]=opened[i,int(plans[i,LEAD])]
            for k in range(2):
                c=int(plans[i,A+k])
                s=int(plans[i,S1+k])
                sign=int(plans[i,SIGN])*(1 if k==0 else -1)
                j=quote_index(quotes,starts,offsets,expiry,days,c,t)
                ids[i,k]=j
                if j>=0:
                    balance+=refresh_mark(i,k,quotes[j,0],sign,mult[s],s,pos,mark,ledger,day)
                part=pos[i,k]*mark[i,k]*mult[s]*margin_rate
                hold=reserves[i,k]*(limit[i,k]-opened[i,k])
                used+=part
                reserved+=hold
                used_m[mech[i]]+=part
                reserved_m[mech[i]]+=hold
        # All older exits and unmatched reductions draw from this minute's shared volume first.
        for ix in range(n):
            i=active[ix]
            e,due=int(plans[i,E]),int(plans[i,DUE])
            ttl,lead=int(plans[i,TTL]),int(plans[i,LEAD])
            if t==e+ttl:
                result[i,MATCHED]=paired(pos[i],units[i])
                trim[i]=pos[i]-int(result[i,MATCHED])*units[i]
                for k in range(2):
                    s=int(plans[i,S1+k])
                    if submitted[i,k] and opened[i,k]<limit[i,k]:
                        journal,ptr=action_log(journal,ptr,i,t,k,CANCEL,0,0.,0.,0.,0.,0.,-1)
                        message_rows,message_count=action_log(message_rows,message_count,i,t,k,ENTRY_TTL,ptr-1,0.,0.,0.,0.,0.,-1)
                        exchange_message[day,int(plans[i,A+k]),0]+=1
                        ledger[day,s,4]+=1
                        balance-=1
                    remaining_reserve=reserves[i,k]*(limit[i,k]-opened[i,k])
                    reserved-=remaining_reserve
                    reserved_m[mech[i]]-=remaining_reserve
                    reserves[i,k]=0.
                    limit[i,k]=opened[i,k]
            if t<e+ttl and not force_exit[i]:
                continue
            # Once the leading contract is past true expiry, waiting for its
            # first exit can never succeed. Flatten any still-tradable follower
            # at its due time, but retain the expired owner's residual failure.
            release=((pos[i,lead]==0 and (not wait or leading_exit[i]<0)) or (leading_exit[i]>=0 and t>leading_exit[i]+wait)
                     or days[d]>expiry[int(plans[i,A+lead])])
            for k in range(2):
                want=pos[i,k] if force_exit[i] or (t>=due and (k==lead or release)) else trim[i,k]
                if want<=0 or (not force_exit[i] and t<due and t<e+ttl+wait):
                    continue
                c,s,j=int(plans[i,A+k]),int(plans[i,S1+k]),ids[i,k]
                sign=int(plans[i,SIGN])*(1 if k==0 else -1)
                if days[d]>expiry[c]:
                    continue
                if oldest and not at_head(active,n,i,k,c,sign,plans,opened,closed,sequence):
                    result[i,FIFO_DELAY]+=1
                    if reorder[i,k]>0:
                        journal,ptr=action_log(journal,ptr,i,t,k,CANCEL,0,0.,0.,0.,0.,0.,-1)
                        message_rows,message_count=action_log(message_rows,message_count,i,t,k,EXIT_FIFO,ptr-1,0.,0.,0.,0.,0.,-1)
                        exchange_message[day,c,0]+=1
                        ledger[day,s,4]+=1
                        balance-=1
                        reorder[i,k]=0
                    continue
                if touched[c]!=t:
                    touched[c]=t
                    direction[c]=0
                    volume[c]=int(quotes[j,4]//div) if j>=0 else 0
                if direction[c]==sign:
                    result[i,LOCK_DELAY]+=1
                    continue
                direction[c]=-sign
                if reorder[i,k]==0:
                    journal,ptr=action_log(journal,ptr,i,t,k,SUBMIT,0,0.,0.,0.,0.,0.,-1)
                    message_rows,message_count=action_log(message_rows,message_count,i,t,k,EXIT_SUBMIT,ptr-1,0.,0.,0.,0.,0.,-1)
                    exchange_message[day,c,0]+=1
                    filled_exit[i,k]=-1
                    ledger[day,s,4]+=1
                    balance-=1
                z=0
                cap=min(want,volume[c])
                kind=TRIM if t<due and not force_exit[i] else EXIT
                while z<cap:
                    lot=closed[i,k]
                    first=times[i,k,lot]
                    today=first//240==d
                    head=fifo_limit(active,n,c,sign,today,first,i,k,t,plans,opened,closed,times,tie)
                    permitted=at_head(active,n,i,k,c,sign,plans,opened,closed,sequence) if oldest else first*tie+2*i+k<=head
                    if not permitted:
                        result[i,FIFO_DELAY]+=1
                        break
                    px=quotes[j,0]
                    held_side=int(sign>0)
                    charged_today=fee_day[c,held_side]>0 if venue else today
                    if venue and charged_today:
                        fee_day[c,held_side]-=1
                    fee=(px-tick*sign)*mult[s]*(rates[d] if charged_today else .23)/1e4
                    slip=tick*mult[s]
                    gross=(px-p0[i,k,lot])*sign*mult[s]
                    journal,ptr=action_log(journal,ptr,i,t,k,kind,1,px,fee,2.,slip,gross,first)
                    if filled_exit[i,k]!=d:
                        exchange_message[day,c,1]+=1
                        filled_exit[i,k]=d
                    ledger[day,s,1]+=fee
                    ledger[day,s,2]+=2.
                    ledger[day,s,3]+=slip
                    balance-=fee+2.+slip
                    used-=px*mult[s]*margin_rate
                    used_m[mech[i]]-=px*mult[s]*margin_rate
                    pos[i,k]-=1
                    if mech[i]==0 and pos[i,k]==0:
                        last_flat[s]=t
                    closed[i,k]+=1
                    if sign>0:
                        longs[c]-=1
                    else:
                        shorts[c]-=1
                    z+=1
                if z:
                    if k==lead and t>=due and leading_exit[i]<0:
                        leading_exit[i]=t
                    trim[i,k]=max(0,trim[i,k]-z)
                    volume[c]-=z
                if z<want:
                    reorder[i,k]+=1
                    if reorder[i,k]==3 or t%240==119 or t%240==239:
                        journal,ptr=action_log(journal,ptr,i,t,k,CANCEL,0,0.,0.,0.,0.,0.,-1)
                        message_rows,message_count=action_log(message_rows,message_count,i,t,k,EXIT_SESSION if t%240==119 or t%240==239 else EXIT_RETRY,ptr-1,0.,0.,0.,0.,0.,-1)
                        exchange_message[day,c,0]+=1
                        ledger[day,s,4]+=1
                        balance-=1
                        reorder[i,k]=0
                else:
                    reorder[i,k]=0
        while c_next<len(c_rows) and plans[c_rows[c_next],E]==t:
            i=c_rows[c_next]
            c_next+=1
            requested=int(plans[i,UNITS])
            trial=requested
            per_unit=0.
            for k in range(2):
                units[i,k]=int(plans[i,U1+k])
                c,s=int(plans[i,A+k]),int(plans[i,S1+k])
                ids[i,k]=quote_index(quotes,starts,offsets,expiry,days,c,t)
                if units[i,k]>0:
                    base=plans[i,N1+k]
                    j=ids[i,k]
                    if j>=0:
                        base=max(base,quotes[j,0]*mult[s])
                        mark[i,k]=quotes[j,0]
                    reserves[i,k]=base*(margin_rate*reserve_factor+.0005)+tick*mult[s]+6.
                    per_unit+=reserves[i,k]*units[i,k]
            free=finance_room(balance,used,reserved,used_m,reserved_m,1,budget,share,w)
            if per_unit>0.:
                trial=min(trial,int(free//per_unit))
            admitted[i,1]=requested
            admitted[i,5]=balance
            admitted[i,6]=used
            admitted[i,7]=reserved
            admitted[i,8]=used_m[1]
            admitted[i,9]=reserved_m[1]
            admitted[i,10]=free
            if trial<1:
                admitted[i,0]=CASH_REJECT
                result[i,REASON]=CASH
                continue
            if risk_mode==2:
                allowed=trial
                while allowed and not projected_risk(active,n,i,allowed,-1,plans,mech,pos,opened,limit,mark,mult,
                                                       sigma[d],cov[d],balance,risk_target,risk_mode):
                    allowed-=1
                admitted[i,3]=trial-allowed
                trial=allowed
                if not trial:
                    admitted[i,0]=RISK_REJECT
                    result[i,REASON]=CASH
                    continue
            admitted[i,0]=ACCEPTED
            admitted[i,2]=trial
            limit[i]=trial*units[i]
            reserved+=per_unit*trial
            reserved_m[1]+=per_unit*trial
            result[i,ADMIT]=t
            result[i,REASON]=ACTIVE
            append_active(active,n,i,plans)
            n+=1
        for i in fill_order(active,n,mech,priority):
            if force_exit[i] or not plans[i,E]<=t<plans[i,E]+plans[i,TTL]:
                continue
            lead=int(plans[i,LEAD])
            for k in range(2):
                if k==lead:
                    target=limit[i,k]
                else:
                    if units[i,lead]==0:
                        continue
                    target=min(limit[i,k],((opened_lag[i] if wait else opened_prev[i])//units[i,lead])*units[i,k])
                want=target-opened[i,k]
                if want<=0:
                    continue
                c,s,j=int(plans[i,A+k]),int(plans[i,S1+k]),ids[i,k]
                sign=int(plans[i,SIGN])*(1 if k==0 else -1)
                if after_delivery[i] and j>=0:
                    delivery_gate[i,0]+=1
                    sleeve=mech[i]
                    bound=min(balance,budget*balance)
                    own_limit=budget*balance*(w if sleeve==0 else 1.-w)
                    if used+reserved>bound or (not share and used_m[sleeve]+reserved_m[sleeve]>own_limit):
                        delivery_gate[i,1]+=1
                        continue
                if touched[c]!=t:
                    touched[c]=t
                    direction[c]=0
                    volume[c]=int(quotes[j,4]//div) if j>=0 else 0
                if direction[c]==-sign or (no_lock and ((sign>0 and shorts[c]>0) or (sign<0 and longs[c]>0))):
                    result[i,LOCK_DELAY]+=1
                    continue
                direction[c]=sign
                if not submitted[i,k]:
                    journal,ptr=action_log(journal,ptr,i,t,k,SUBMIT,0,0.,0.,0.,0.,0.,-1)
                    message_rows,message_count=action_log(message_rows,message_count,i,t,k,ENTRY_SUBMIT,ptr-1,0.,0.,0.,0.,0.,-1)
                    exchange_message[day,c,0]+=1
                    filled_entry[i,k]=-1
                    balance-=1
                    ledger[day,s,4]+=1
                    submitted[i,k]=1
                z=min(want,volume[c])
                if z<=0:
                    continue
                px=quotes[j,0]
                if mech[i]==0 or risk_mode==2:
                    mark[i,k]=px
                    before=z
                    while z and not projected_risk(active,n,i,z,k,plans,mech,pos,opened,limit,mark,mult,
                                                       sigma[d],cov[d],balance,risk_target,risk_mode):
                        z-=1
                    admitted[i,4]+=before-z
                margin=px*mult[s]*margin_rate
                fee_unit=(px+tick*sign)*mult[s]*.23/1e4
                slip_unit=tick*mult[s]
                cost=fee_unit+2.+slip_unit
                extra=margin+cost-reserves[i,k]
                if extra>0:
                    free=finance_room(balance,used,reserved,used_m,reserved_m,mech[i],budget,share,w)
                    z=min(z,max(0,int(free//extra)))
                elif balance-used-reserved<0:
                    z=0
                if z<=0:
                    continue
                lot=opened[i,k]
                p0[i,k,lot:lot+z]=px
                times[i,k,lot:lot+z]=t
                fee=fee_unit*z
                slip=slip_unit*z
                broker=2.*z
                journal,ptr=action_log(journal,ptr,i,t,k,ENTER,z,px,fee,broker,slip,0.,t)
                if filled_entry[i,k]!=d:
                    exchange_message[day,c,1]+=1
                    filled_entry[i,k]=d
                balance-=fee+broker+slip
                ledger[day,s,1]+=fee
                ledger[day,s,2]+=broker
                ledger[day,s,3]+=slip
                used+=margin*z
                used_m[mech[i]]+=margin*z
                reserved-=reserves[i,k]*z
                reserved_m[mech[i]]-=reserves[i,k]*z
                for k0 in range(z):
                    sequence[i,k,lot+k0]=next_lot
                    next_lot+=1
                if venue:
                    fee_day[c,int(sign>0)]+=z
                opened[i,k]+=z
                pos[i,k]+=z
                mark[i,k]=px
                volume[c]-=z
                if sign>0:
                    longs[c]+=z
                else:
                    shorts[c]+=z
        kept=0
        used_m[:]=0.
        reserved_m[:]=0.
        end_margin=end_res=long=short=wrong=held=beta_exposure=gross_beta=0.
        for ix in range(n):
            i=active[ix]
            e,due=int(plans[i,E]),int(plans[i,DUE])
            if (force_exit[i] or t>=e+plans[i,TTL]) and pos[i,0]+pos[i,1]==0:
                result[i,FINISH]=t
                result[i,OPENED]=opened[i].sum()
                result[i,CLOSED]=closed[i].sum()
                if delivered[i]>0:
                    result[i,REASON]=DELIVERY_CLOSED
                elif result[i,MATCHED]>0:
                    result[i,REASON]=FULL if result[i,MATCHED]==plans[i,UNITS] else PARTIAL
                    result[i,DELAY]=max(0,t-due)
                else:
                    result[i,REASON]=ROLLBACK if opened[i].sum()>0 else NO_FILL
                continue
            active[kept]=i
            kept+=1
            matched=paired(pos[i],units[i])
            bare=0.
            bare_lots=0
            for k in range(2):
                s=int(plans[i,S1+k])
                sign=int(plans[i,SIGN])*(1 if k==0 else -1)
                j=ids[i,k]
                if j>=0:
                    balance+=refresh_mark(i,k,quotes[j,3],sign,mult[s],s,pos,mark,ledger,day)
                nominal=pos[i,k]*mark[i,k]*mult[s]
                portion=nominal*margin_rate
                pending_cost=reserves[i,k]*(limit[i,k]-opened[i,k])
                end_margin+=portion
                end_res+=pending_cost
                used_m[mech[i]]+=portion
                reserved_m[mech[i]]+=pending_cost
                long+=nominal if sign>0 else 0.
                short+=nominal if sign<0 else 0.
                beta_amount=nominal*(plans[i,BETA] if k==0 else 1.)
                beta_exposure+=sign*beta_amount
                gross_beta+=beta_amount
                extra=pos[i,k]-matched*units[i,k]
                bare+=extra*mark[i,k]*mult[s]
                bare_lots+=extra
            held+=pos[i,0]+pos[i,1]
            result[i,WRONG_LOTS]=max(result[i,WRONG_LOTS],bare_lots)
            result[i,WRONG_VALUE]=max(result[i,WRONG_VALUE],bare)
            result[i,WRONG_BARS]+=bare_lots>0
            result[i,WRONG_NIGHT]+=(bare_lots>0 and t%240==239)
            wrong+=bare
        n=kept
        # F1 admission executes here, after the actual decision close, and
        # only affects held/pending state for subsequent trading bars.
        while f1_next<len(f1_rows) and slot_dec[f1_rows[f1_next]]==t:
            i=f1_rows[f1_next]
            f1_next+=1
            s=int(plans[i,S1])
            busy=last_flat[s]==t
            for ix in range(n):
                j=active[ix]
                if mech[j]==0 and int(plans[j,S1])==s:
                    busy=True
            if busy:
                admitted[i,0]=BUSY
                result[i,REASON]=OVERLAP
                continue
            units[i,0]=1
            units[i,1]=0
            mark[i,0]=dec_close[i]
            per=dec_close[i]*mult[s]*(margin_rate*reserve_factor+.0005)+tick*mult[s]+6.
            requested=int(plans[i,UNITS])
            risk_count=requested
            while risk_count and not projected_risk(active,n,i,risk_count,-1,plans,mech,pos,opened,limit,mark,mult,
                                                   sigma[d],cov[d],balance,risk_target,risk_mode):
                risk_count-=1
            free=finance_room(balance,end_margin,end_res,used_m,reserved_m,0,budget,share,w)
            trial=min(risk_count,int(free//per))
            admitted[i,1]=requested
            admitted[i,2]=trial
            admitted[i,3]=requested-risk_count
            admitted[i,5]=balance
            admitted[i,6]=end_margin
            admitted[i,7]=end_res
            admitted[i,8]=used_m[0]
            admitted[i,9]=reserved_m[0]
            admitted[i,10]=free
            if not trial:
                admitted[i,0]=RISK_REJECT if risk_count==0 else CASH_REJECT
                result[i,REASON]=CASH
                continue
            admitted[i,0]=ACCEPTED
            limit[i,0]=trial
            reserves[i,0]=per
            end_res+=per*trial
            reserved_m[0]+=per*trial
            result[i,ADMIT]=t
            result[i,REASON]=ACTIVE
            append_active(active,n,i,plans)
            n+=1
        if n and risk_target>0:
            drift[i0]=not projected_risk(active,n,-1,0,-1,plans,mech,pos,opened,limit,mark,mult,
                                          sigma[d],cov[d],balance,risk_target,risk_mode)
        sleeve_use[i0,0]=used_m[0]
        sleeve_use[i0,1]=reserved_m[0]
        sleeve_use[i0,2]=used_m[1]
        sleeve_use[i0,3]=reserved_m[1]
        peak=max(peak,balance)
        tape[i0]=np.array([balance,end_margin,end_res,balance-end_margin-end_res,long,short,wrong,held,balance/peak-1,long-short,beta_exposure,gross_beta])
        if t%240!=239:
            continue
        # Validate every due lot before posting a single settlement journal entry.
        missing=np.empty((2*n,2),np.int64)
        count_missing=0
        for ix in range(n):
            i=active[ix]
            for k in range(2):
                if not pos[i,k]:
                    continue
                c=int(plans[i,A+k])
                if expiry[c]<days[d] or (expiry[c]==days[d] and not (np.isfinite(price[c]) and price[c]>0)):
                    missing[count_missing]=np.array([t,c])
                    count_missing+=1
        if count_missing:
            failure=missing[:count_missing]
            end_written=i0+1
            break
        eod_before[day]=tape[i0]
        kept=0
        for ix in range(n):
            i=active[ix]
            trigger=False
            for k in range(2):
                c=int(plans[i,A+k])
                if expiry[c]==days[d] and (pos[i,k]>0 or limit[i,k]>opened[i,k]):
                    trigger=True
            if not trigger:
                active[kept]=i
                kept+=1
                continue
            eod_changed[day]=True
            force_exit[i]=True
            for k in range(2):
                c,s=int(plans[i,A+k]),int(plans[i,S1+k])
                pending=limit[i,k]-opened[i,k]
                released=pending*reserves[i,k]
                if pending>0 or (expiry[c]==days[d] and reorder[i,k]>0):
                    order_void,void_count=append(order_void,void_count,np.array(
                        [float(i),float(t),float(k),float(c),float(pending),float(submitted[i,k]),(1. if reorder[i,k]>0 else 0.),released]))
                limit[i,k]=opened[i,k]
                reserves[i,k]=0.
                submitted[i,k]=0
                if expiry[c]!=days[d]:
                    continue
                reorder[i,k]=0
                sign=int(plans[i,SIGN])*(1 if k==0 else -1)
                mark0=mark[i,k]
                for lot in range(closed[i,k],opened[i,k]):
                    px=price[c]
                    variation=(px-mark0)*sign*mult[s]
                    life=(px-p0[i,k,lot])*sign*mult[s]
                    exchange=px*mult[s]*delivery_bp[d]/1e4
                    broker=px*mult[s]*broker_bp/1e4
                    cash_rows,delivery_count=append(cash_rows,delivery_count,np.array([
                        float(i),float(t),float(k),float(c),float(sign),float(sequence[i,k,lot]),
                        float(times[i,k,lot]),p0[i,k,lot],mark0,px,variation,life,exchange,broker,mark0*mult[s]*margin_rate]))
                    balance+=variation-exchange-broker
                    ledger[day,s,0]+=variation
                    ledger[day,s,1]+=exchange
                    ledger[day,s,2]+=broker
                    delivered[i]+=1
                if sign>0:
                    longs[c]-=pos[i,k]
                else:
                    shorts[c]-=pos[i,k]
                if pos[i,k]>0:
                    mark[i,k]=price[c]
                fee_day[c,:]=0
                pos[i,k]=0
                closed[i,k]=opened[i,k]
                trim[i,k]=0
            if pos[i].sum()>0:
                active[kept]=i
                kept+=1
            else:
                result[i,OPENED]=opened[i].sum()
                result[i,CLOSED]=closed[i].sum()
                result[i,FINISH]=t
                result[i,REASON]=DELIVERY_CLOSED if delivered[i]>0 else (
                    PARTIAL if result[i,MATCHED]>0 else (ROLLBACK if opened[i].sum()>0 else EXPIRED_ORDER))
        n=kept
        if eod_changed[day]:
            for ix in range(n):
                i=active[ix]
                if (limit[i]>opened[i]).any():
                    after_delivery[i]=True
            used_m[:]=0.
            reserved_m[:]=0.
            long=short=held=wrong=beta_exposure=gross_beta=0.
            for ix in range(n):
                i=active[ix]
                matched=paired(pos[i],units[i])
                for k in range(2):
                    s=int(plans[i,S1+k])
                    sg=plans[i,SIGN]*(1-2*k)
                    nominal=pos[i,k]*mark[i,k]*mult[s]
                    long+=nominal if sg>0 else 0.
                    short+=nominal if sg<0 else 0.
                    beta=nominal*(plans[i,BETA] if k==0 else 1.)
                    beta_exposure+=sg*beta
                    gross_beta+=beta
                    held+=pos[i,k]
                    wrong+=(pos[i,k]-matched*units[i,k])*mark[i,k]*mult[s]
                    used_m[mech[i]]+=nominal*margin_rate
                    reserved_m[mech[i]]+=reserves[i,k]*(limit[i,k]-opened[i,k])
            end_margin=used_m.sum()
            end_res=reserved_m.sum()
            sleeve_use[i0,0]=used_m[0]
            sleeve_use[i0,1]=reserved_m[0]
            sleeve_use[i0,2]=used_m[1]
            sleeve_use[i0,3]=reserved_m[1]
            if risk_target>0:
                drift[i0]=not projected_risk(active,n,-1,0,-1,plans,mech,pos,opened,limit,mark,mult,
                                              sigma[d],cov[d],balance,risk_target,risk_mode)
            peak=max(peak,balance)
            post=balance/peak-1
            close_dd=min(tape[i0,MARK_DRAWDOWN],post)
            tape[i0]=np.array([balance,end_margin,end_res,balance-end_margin-end_res,long,short,wrong,
                              held,close_dd,long-short,beta_exposure,gross_beta])
        day_fee=0.
        for c in range(len(expiry)):
            cost=settlement_message_fee(days[d],int(exchange_message[day,c,0]),int(exchange_message[day,c,1]))
            exchange_message[day,c,2]=cost
            day_fee+=cost
        if day_fee>0:
            message_pre[day]=balance
            balance-=day_fee
            tape[i0,EQUITY]=balance
            tape[i0,AVAILABLE]-=day_fee
            tape[i0,MARK_DRAWDOWN]=min(tape[i0,MARK_DRAWDOWN],balance/peak-1)
            for ix in range(n):
                i=active[ix]
                if (limit[i]>opened[i]).any():
                    after_delivery[i]=True
            if risk_target>0:
                drift[i0]=not projected_risk(active,n,-1,0,-1,plans,mech,pos,opened,limit,mark,mult,
                                              sigma[d],cov[d],balance,risk_target,risk_mode)
    for ix in range(n):
        i=active[ix]
        result[i,OPENED]=opened[i].sum()
        result[i,CLOSED]=closed[i].sum()
        result[i,REASON]=(DELIVERY_OPEN if delivered[i]>0 else RESIDUAL) if pos[i].sum()>0 else (ROLLBACK if opened[i].sum()>0 else NO_FILL)
    pending=pos.copy()
    return (tape[:end_written],ledger[:(end_written+239)//240],result,journal[:ptr],pending,mark,admitted,
            drift[:end_written],sleeve_use[:end_written],cash_rows[:delivery_count],order_void[:void_count],
            message_rows[:message_count],delivered,eod_before[:(end_written+239)//240],eod_changed[:(end_written+239)//240],delivery_gate,failure,
            exchange_message[:(end_written+239)//240],message_pre[:(end_written+239)//240])
