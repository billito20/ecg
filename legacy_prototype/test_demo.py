"""Exercise the rendered local app and its user controls with real held-out ECG."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_demo_replay_controls_and_ppg_rejection():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'demo.py'),default_timeout=60).run()
    assert not app.exception
    assert not app.error
    assert len(app.get('plotly_chart'))==1
    assert len(app.dataframe)==1
    assert len(app.dataframe[0].value)>0
    initial=app.session_state['cursor']
    app.button[0].click().run()
    assert app.session_state['playing'] is True
    app.session_state['last_tick']-=1.
    app.run()
    assert app.session_state['cursor']>initial
    app.button[1].click().run()
    assert app.session_state['playing'] is False
    record=app.sidebar.selectbox[0].options[-1]
    app.sidebar.selectbox[0].select(record).run()
    assert not app.exception and app.session_state['record']==record
    app.sidebar.selectbox[1].select('PPG (unsupported)').run()
    assert len(app.error)==1 and 'PPG input rejected' in app.error[0].value
