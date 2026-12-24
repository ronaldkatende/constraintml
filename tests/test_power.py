import pandas as pd
import numpy as np
from constraintml_frontier.datasets import power_arrays

def test_causal_power():
    t=pd.date_range('2010-01-01',periods=1000,freq='min'); values=np.arange(len(t))/100
    d=pd.DataFrame({'Date':t.strftime('%d/%m/%Y'),'Time':t.strftime('%H:%M:%S'),'Global_active_power':values,'Voltage':230.,'Global_reactive_power':1.,'Sub_metering_1':0.,'Sub_metering_2':0.,'Sub_metering_3':0.})
    splits,features,groups=power_arrays(d)
    for (X,y),(a,b) in zip(splits,[(0,600),(600,800),(800,1000)]):
        assert len(y)==b-a-75
        np.testing.assert_allclose(X[:,features.index('power_now')],values[a+60:b-15],rtol=1e-6)
        np.testing.assert_array_equal(y,values[a+75:b]>=2)
