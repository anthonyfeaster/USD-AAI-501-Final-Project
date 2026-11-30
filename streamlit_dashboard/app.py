"""Bay Wheels dashboard. Run from the repository with: streamlit run streamlit_dashboard/app.py
Needs streamlit >= 1.58 (lazy tabs) and plotly >= 5.24 (scatter_map)."""
from datetime import timedelta
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='Baywheels Ridership Dashboard', page_icon='🚲', layout='wide')

ROOT = next((p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents] if (p / 'data').is_dir()), Path(__file__).resolve().parent.parent)
DATA, OUT, FIG = ROOT / 'data', ROOT / 'outputs', ROOT / 'figures'
FEATURES = ['hour', 'day_of_week', 'month', 'is_weekend', 'lag_1h', 'lag_24h', 'lag_168h']
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
START, END = pd.Timestamp('2026-10-01'), pd.Timestamp('2026-11-01')

# ---------------------------------------------------------------- look & feel
BAY, ORANGE, FOG, INK = '#38A6B5', '#F07850', '#8AA1AB', '#8495A7'  # bay water, Golden Gate orange, fog, ink
COLOR_MAP = {'member': BAY, 'casual': ORANGE}
px.defaults.color_discrete_sequence = [BAY, ORANGE, '#5B8DB8', '#C9A227', '#6B7F3A']
FLOW_SCALE = [[0, ORANGE], [0.5, '#EDEFF0'], [1, BAY]]  # orange = loses bikes, teal = gains bikes

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea { font-family: 'Instrument Sans', sans-serif; }
.block-container { padding-top: 3.5rem; max-width: 1500px; }
[data-testid="stMainBlockContainer"] h1, .block-container h1 { font-size: clamp(2.4rem, 4vw, 3.4rem) !important; line-height: 1.15; letter-spacing: -.035em; }
.block-container h2 { font-size: 1.65rem !important; letter-spacing: -.02em; }
.block-container h3 { font-size: 1.25rem !important; }
.app-title { font-size: clamp(1.8rem, 3vw, 2.7rem); font-weight: 700; letter-spacing: -0.02em; margin: 0; line-height: 1.15; }
.app-sub { opacity: .85; margin: .2rem 0 1.1rem 0; }
[data-testid="stMetric"] { border-left: 4px solid #0F6B7A; background: rgba(138,161,171,.12); padding: .7rem 1rem; border-radius: 10px; }
[data-testid="stMetricValue"] { font-weight: 650; font-size: clamp(1.15rem, 2vw, 1.8rem); letter-spacing: -0.01em; }
.stTabs [data-baseweb="tab-list"] { gap: .9rem; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { font-weight: 600; padding: .75rem .45rem; }
.stTabs [data-baseweb="tab"] p { font-size: 1rem; font-weight: 600; }
[data-testid="stMetricLabel"] p { font-size: .95rem; }
[data-testid="stMetric"] { min-height: 100px; border: 1px solid rgba(138,161,171,.22); border-left: 5px solid #55D6E4; }
section[data-testid="stSidebar"] h2 { font-size: 1.1rem; }
.insight { border-left: 3px solid #E0502D; padding: .15rem .8rem; margin: .1rem 0; }
</style>
""", unsafe_allow_html=True)

frag = getattr(st, 'fragment', lambda f: f)  # reruns only the widget's section, not the whole app


def chart(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=24, r=24, t=65, b=55),
                      title=dict(x=0.02, font=dict(size=19)), font=dict(size=13),
                      legend=dict(title_text='', orientation='h', y=-0.22),
                      hoverlabel=dict(font_size=14))
    if not any(t.type in ('scattermap', 'scattermapbox', 'pie') for t in fig.data):
        fig.update_xaxes(automargin=True)
        fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width='stretch', config={'displaylogo': False})


# ---------------------------------------------------------------- data + models (unchanged logic)
# The shared frames returned by these loaders are read-only to callers.
@st.cache_resource(show_spinner='Loading cleaned trips...', max_entries=1)
def load_trips(path, version):
    cols = ['started_at', 'ended_at', 'duration_min', 'member_casual', 'rideable_type', 'start_station_id', 'end_station_id', 'start_station_name', 'end_station_name', 'start_lat', 'start_lng', 'end_lat', 'end_lng']

    def read(f):
        return pd.read_csv(
            f,
            usecols=lambda c: c in cols,
            dtype={
                'start_station_id': 'category',
                'end_station_id': 'category',
                'start_station_name': 'category',
                'end_station_name': 'category',
                'member_casual': 'category',
                'rideable_type': 'category',
                'duration_min': 'float32',
                'start_lat': 'float32',
                'start_lng': 'float32',
                'end_lat': 'float32',
                'end_lng': 'float32'
            },
            parse_dates=['started_at', 'ended_at']
        )
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as z:
            member = next(n for n in z.namelist() if Path(n).name == 'baywheels_clean.csv' and not n.startswith('__MACOSX/'))
            with z.open(member) as f:
                df = read(f)
    elif path.suffix.lower() == '.parquet':
        df = pd.read_parquet(path)
        df = df.loc[:, df.columns.isin(cols)]
        for col in ('duration_min', 'start_lat', 'start_lng', 'end_lat', 'end_lng'):
            if col in df:
                df[col] = df[col].astype('float32')
    else:
        df = read(path)
    df['started_at'] = pd.to_datetime(df.started_at)
    if 'ended_at' in df:
        df['ended_at'] = pd.to_datetime(df.ended_at)
    if 'duration_min' not in df:
        df['duration_min'] = ((df.ended_at - df.started_at).dt.total_seconds() / 60).astype('float32')
    df['date'] = df.started_at.dt.normalize()
    df['hour'] = df.started_at.dt.hour.astype('int8')
    df['dow'] = df.started_at.dt.day_of_week.astype('int8')
    months = df.started_at.dt.to_period('M').astype('category')
    df['month'] = months.cat.rename_categories(str)
    for c in ['start_station_id', 'end_station_id', 'member_casual', 'rideable_type', 'start_station_name', 'end_station_name']:
        if c in df:
            df[c] = df[c].astype('category')
    return df


@st.cache_resource(show_spinner='Loading hourly features...', max_entries=1)
def load_hourly(path, version):
    dtypes = dict.fromkeys(['hour', 'day_of_week', 'month'], 'int8')
    dtypes.update(dict.fromkeys(['rides', 'lag_1h', 'lag_24h', 'lag_168h'], 'float32'))
    dtypes['start_station_id'] = 'category'
    df = pd.read_csv(path, usecols=FEATURES + ['start_station_id', 'hour_start', 'rides'],
                     dtype=dtypes, parse_dates=['hour_start'])
    if pd.api.types.is_integer_dtype(df.is_weekend):
        df['is_weekend'] = df.is_weekend.astype('int8')
    if df.duplicated(['start_station_id', 'hour_start']).any():
        raise ValueError('Duplicate station-hour rows in model-ready data.')
    return df


@st.cache_data(max_entries=1)
def baseline_tables(path, version):
    df = load_hourly(path, version)
    history = df.hour_start.ge('2026-05-01') & df.hour_start.lt(START)
    h = df.loc[history, ['start_station_id', 'day_of_week', 'hour', 'rides']]
    if h.empty:
        raise ValueError('May–September baseline history is missing.')
    rides = h.rides.astype('float64')
    return (rides.groupby([h.start_station_id, h.day_of_week, h.hour], observed=True).mean(),
            rides.groupby(h.start_station_id, observed=True).mean(), rides.mean())


@st.cache_resource(max_entries=1)
def load_ml(path, version):
    return joblib.load(path)


def predict(name, rows, hourly_path):
    if name == 'Historical Average':
        avg, station, overall = baseline_tables(hourly_path, hourly_path.stat().st_mtime_ns)
        return rows.join(avg.rename('forecast'), on=['start_station_id', 'day_of_week', 'hour']).forecast.fillna(rows.start_station_id.map(station)).fillna(overall).to_numpy()
    p = OUT / '05_final_model.joblib'
    artifact = load_ml(p, p.stat().st_mtime_ns)
    if isinstance(artifact, dict):
        model, features = artifact['model'], artifact['features']
    else:
        model, features = artifact, list(getattr(artifact, 'feature_names_in_', FEATURES))
    return np.maximum(model.predict(rows[features]), 0)


def art_version():
    return tuple((OUT / n).stat().st_mtime_ns if (OUT / n).is_file() else 0 for n in ['05_final_model.joblib'])


@st.cache_data(show_spinner='Scoring every station for the day...', max_entries=8)
def day_predictions(name, day, hourly_path, hourly_version, artifacts_version):
    hp = Path(hourly_path)
    h = load_hourly(hp, hourly_version)
    start = pd.Timestamp(day)
    rows = h.loc[h.hour_start.ge(start) & h.hour_start.lt(start + pd.Timedelta(days=1))].copy()
    rows['start_station_id'] = rows.start_station_id.astype(str)
    rows['Predicted'] = predict(name, rows, hp) if not rows.empty else np.array([], dtype=float)
    rows['rides'] = rows.rides.astype('int64')
    return rows[['start_station_id', 'hour_start', 'hour', 'rides', 'Predicted']].sort_values(['start_station_id', 'hour_start']).reset_index(drop=True)


def station_info(df):
    a = df.groupby('start_station_id', observed=True).agg(station=('start_station_name', 'first'), lat=('start_lat', 'mean'), lon=('start_lng', 'mean'), departures=('started_at', 'size'))
    b = df.groupby('end_station_id', observed=True).agg(end_name=('end_station_name', 'first'), end_lat=('end_lat', 'mean'), end_lon=('end_lng', 'mean'), arrivals=('started_at', 'size'))
    a.index = a.index.astype(str)
    b.index = b.index.astype(str)
    s = a.join(b, how='outer')
    s['station'] = s.station.astype(object).fillna(s.end_name.astype(object))
    s['lat'] = s.lat.fillna(s.end_lat)
    s['lon'] = s.lon.fillna(s.end_lon)
    s[['departures', 'arrivals']] = s[['departures', 'arrivals']].fillna(0).astype(int)
    s['net_flow'] = s.arrivals - s.departures
    return s.rename_axis('start_station_id').reset_index()


def pct_delta(cur, prev):
    return None if not prev or pd.isna(prev) else f'{(cur - prev) / prev:+.1%}'


def top_counts(series, n=8):
    vc = series.value_counts().head(n)
    out = pd.DataFrame({'station': vc.index.astype(str), 'rides': vc.values})
    return out[out.rides > 0].sort_values('rides')


@st.cache_data(max_entries=1)
def dataset_station_info(path, version, _trips):
    return station_info(_trips)


# ---------------------------------------------------------------- sidebar
st.title("Baywheels Ridership Dashboard")
st.markdown('<p class="app-sub">San Francisco Bay Area · May–October 2026 · Ridership analytics and hourly demand forecasting</p>', unsafe_allow_html=True)

st.sidebar.header('Filters')
paths = [DATA / n for n in ['Cleaned Dataset/baywheels_clean.csv', 'baywheels_clean.csv', 'cleaned_dataset.zip', 'Cleaned Dataset.zip', 'baywheels_clean.parquet']]
source = next((p for p in paths if p.is_file()), None)
path = Path(st.sidebar.text_input('Cleaned dataset path', str(source or paths[0]))).expanduser()

trips = cur = prev = metadata = None
n_days = prev_days = 1
comparison_label = "previous period"
if path.is_file():
    try:
        trips = load_trips(path, path.stat().st_mtime_ns)
        if trips.empty:
            raise ValueError('Cleaned dataset is empty.')
        bounds = (trips.date.min().date(), trips.date.max().date())
        months = pd.period_range(bounds[0], bounds[1], freq='M')
        month_options = {m.strftime('%B %Y'): m for m in months}
        preset = st.radio('Reporting period', ['All time', *month_options, 'Last 7 days', 'Last 30 days', 'Custom'], horizontal=True, key='reporting_period')
        lo, hi = bounds
        if preset in month_options:
            month = month_options[preset]
            lo = max(bounds[0], month.start_time.date())
            hi = min(bounds[1], month.end_time.date())
        elif preset == 'Last 7 days':
            lo = max(bounds[0], bounds[1] - timedelta(days=6))
        elif preset == 'Last 30 days':
            lo = max(bounds[0], bounds[1] - timedelta(days=29))
        elif preset == 'Custom':
            picked = st.date_input('Pick dates', bounds, min_value=bounds[0], max_value=bounds[1])
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                lo, hi = picked
        filters = np.ones(len(trips), dtype=bool)
        for c, label in [('member_casual', 'Rider type'), ('rideable_type', 'Bike type')]:
            if c in trips:
                options = sorted(trips[c].dropna().unique().tolist())
                chosen = st.sidebar.multiselect(label, options, default=options)
                filters &= trips[c].isin(chosen).to_numpy()
        hours = st.sidebar.slider('Hours of day', 0, 23, (0, 23))
        daytype = st.sidebar.radio('Days', ['All days', 'Weekdays', 'Weekends'], horizontal=True)
        filters &= trips.hour.between(*hours).to_numpy()
        if daytype == 'Weekdays':
            filters &= (trips.dow < 5).to_numpy()
        elif daytype == 'Weekends':
            filters &= (trips.dow >= 5).to_numpy()
        n_days = (hi - lo).days + 1
        t_lo = pd.Timestamp(lo)
        current = filters & trips.date.between(t_lo, pd.Timestamp(hi)).to_numpy()
        cur = trips if current.all() else trips.loc[current]
        if preset in month_options:
            previous_month = month_options[preset] - 1
            prev_lo = previous_month.start_time.normalize()
            prev_hi = previous_month.end_time.normalize()
            comparison_label = previous_month.strftime('%B %Y')
        else:
            prev_lo = t_lo - pd.Timedelta(days=n_days)
            prev_hi = t_lo - pd.Timedelta(days=1)
            comparison_label = f'the previous {n_days} days'
        prev_days = (prev_hi - prev_lo).days + 1
        prev = trips.iloc[0:0]
        if prev_lo >= pd.Timestamp(bounds[0]) and prev_hi <= pd.Timestamp(bounds[1]):
            prev = trips.loc[filters & trips.date.between(prev_lo, prev_hi).to_numpy()]
        st.caption(f'Full dataset: {len(trips):,} rides · Selected period: {lo:%b %d, %Y} – {hi:%b %d, %Y}')
        if {'start_station_id', 'end_station_id', 'start_station_name', 'end_station_name', 'start_lat', 'start_lng', 'end_lat', 'end_lng'}.issubset(trips.columns):
            metadata = dataset_station_info(path, path.stat().st_mtime_ns, trips)
        st.sidebar.caption(f'{len(cur):,} rides in view · {n_days} days')
    except Exception as e:
        st.warning(f'Cleaned data could not be loaded: {e}')
        cur = None
else:
    st.sidebar.info('Place the cleaned CSV or cleaned_dataset.zip in data/. Forecasting and metrics can still work independently.')
st.sidebar.caption('Filters apply to historical views, rider insights and weather. Forecasts and rebalancing cover all rider and bike types.')

overview, time, stations, forecast, performance, balance, segments, weather, about = st.tabs(['Overview', 'Time Patterns', 'Stations & Map', 'Demand Forecasting', 'Model Performance', 'Rebalancing', 'Rider & Bike Insights', 'Weather', 'Methodology'], on_change='rerun', key='dashboard_tab')

# ---------------------------------------------------------------- overview
if overview.open:
    with overview:
        st.header('Ridership overview')
        if cur is None or cur.empty:
            st.info('No rides match these filters. Widen the date range or hours in the sidebar.')
        else:
            d = cur
            perday = len(d) / n_days
            c = st.columns(4)
            c[0].metric('Total rides', f'{len(d):,}', pct_delta(len(d), len(prev)) if len(prev) else None)
            c[1].metric('Rides per day', f'{perday:,.0f}', pct_delta(perday, len(prev) / prev_days) if len(prev) else None)
            c[2].metric('Median duration', f'{d.duration_min.median():.1f} min', f'{d.duration_min.median() - prev.duration_min.median():+.1f} min' if len(prev) else None, delta_color='off')
            if 'member_casual' in d:
                share, pshare = (d.member_casual == 'member').mean(), (prev.member_casual == 'member').mean() if len(prev) else None
                c[3].metric('Member share', f'{share:.1%}', f'{(share - pshare) * 100:+.1f} pp' if pshare is not None else None, delta_color='off')
            else:
                c[3].metric('Member share', 'N/A')
            if len(prev):
                st.caption(f'Changes compare against {comparison_label}.')

            with st.expander('Monthly ride totals across the full dataset', expanded=True):
                monthly = trips.loc[filters, 'month'].value_counts(sort=False).rename('rides').reindex([str(m) for m in months], fill_value=0).reset_index()
                monthly.columns = ['month', 'rides']
                monthly['Month'] = pd.to_datetime(monthly.month).dt.strftime('%b %Y')
                monthly['Selected'] = monthly.month.eq(str(month_options[preset])) if preset in month_options else True
                fig = px.bar(monthly, x='Month', y='rides', text_auto=',', title='Monthly ridership', labels={'rides': 'Total rides'})
                fig.update_traces(marker_color=[BAY if selected else FOG for selected in monthly.Selected], textposition='outside', cliponaxis=False)
                fig.update_yaxes(range=[0, max(1, monthly.rides.max()) * 1.18])
                chart(fig, 320)
                st.caption('All months shown; rider, bike, hour and weekday filters still apply. Select a reporting period above to explore a month.')

            peak_hour = int(d.groupby('hour').size().idxmax())
            busiest = DAYS[int(d.groupby('dow').size().idxmax())]
            notes = [f'Peak hour is **{peak_hour:02d}:00**, and **{busiest}** is the busiest day.']
            if {'start_station_id', 'start_station_name'}.issubset(d.columns):
                counts = d.start_station_id.value_counts()
                if not counts.empty and counts.iloc[0] > 0:
                    sid = counts.index[0]
                    names = d.loc[d.start_station_id == sid, 'start_station_name'].dropna().astype(str).value_counts()
                    name = names.index[0] if not names.empty else str(sid)
                    notes.append(f'Busiest departure station: **{name} ({sid})**.')
            if 'rideable_type' in d and d.rideable_type.notna().any():
                bike = d.rideable_type.value_counts(normalize=True)
                name = str(bike.index[0]).replace('_', ' ')
                notes.append(f'**{bike.iloc[0]:.0%}** of rides use **{name}s**.')
            with st.container(border=True):
                st.markdown('**Ridership highlights**')
                for n in notes:
                    st.markdown(n)

            o1, o2, o3 = st.columns([2, 1, 1])
            gran = o1.radio('Group by', ['Daily', 'Weekly', 'Monthly'], horizontal=True)
            split = o2.toggle('Split by rider type', value='member_casual' in d, disabled='member_casual' not in d)
            keys = [pd.Grouper(key='date', freq={'Daily': 'D', 'Weekly': 'W', 'Monthly': 'MS'}[gran])] + (['member_casual'] if split else [])
            t = d.groupby(keys, observed=True).size().reset_index(name='rides')
            fig = px.area(t, x='date', y='rides', color='member_casual' if split else None, color_discrete_map=COLOR_MAP, title=f'{gran} ridership', labels={'date': 'Date', 'rides': 'Rentals', 'member_casual': 'Rider type'})
            if not split and gran == 'Daily':
                t['avg'] = t.rides.rolling(7, min_periods=1).mean()
                fig.add_scatter(x=t.date, y=t.avg, name='7-day average', line=dict(color=INK, dash='dot'))
            chart(fig)
            o3.download_button('Download this series', t.to_csv(index=False), 'ridership_series.csv', 'text/csv')

            l, m, r = st.columns(3)
            with l:
                if 'member_casual' in d:
                    chart(px.pie(d.member_casual.value_counts().reset_index(), names='member_casual', values='count', hole=.55, color='member_casual', color_discrete_map=COLOR_MAP, title='Rider type'), 300)
            with m:
                if 'rideable_type' in d:
                    chart(px.pie(d.rideable_type.value_counts().reset_index(), names='rideable_type', values='count', hole=.55, title='Bike type'), 300)
            with r:
                dow = d.groupby('dow').size().reindex(range(7), fill_value=0).rename('rides').reset_index()
                dow['day'] = [DAYS[i] for i in dow.dow]
                chart(px.bar(dow, x='day', y='rides', title='Rentals by day of week', labels={'day': 'Day', 'rides': 'Rentals'}), 300)
            with st.expander('Ride duration'):
                chart(px.histogram(d.sample(min(len(d), 100000), random_state=42), x='duration_min', nbins=60, color='member_casual' if 'member_casual' in d else None, color_discrete_map=COLOR_MAP, barmode='overlay', opacity=.65, histnorm='percent', title='Ride duration, % of rides (sample of up to 100,000)'), 320)

# ---------------------------------------------------------------- time patterns
if time.open:
    with time:
        st.header('When riders travel')
        if cur is None or cur.empty:
            st.info('No rides match these filters.')
        else:
            d = cur
            heat = d.groupby(['dow', 'hour']).size().unstack(fill_value=0).reindex(index=range(7), columns=range(24), fill_value=0)
            heat.index = DAYS
            fig = px.imshow(heat, aspect='auto', color_continuous_scale=[[0, '#F1F4F5'], [1, BAY]], labels={'x': 'Hour', 'y': '', 'color': 'Rides'}, title='Rental activity by day and hour')
            fig.update_traces(hovertemplate='%{y} %{x}:00<br>%{z:,} rides<extra></extra>')
            chart(fig, 340)

            a, b = st.columns(2)
            with a:
                normalize = st.toggle('Show share of each group’s rides', value=True)
                g = ['hour'] + (['member_casual'] if 'member_casual' in d else [])
                hourly = d.groupby(g, observed=True).size().reset_index(name='rides')
                if normalize:
                    hourly['rides'] = hourly.rides / hourly.groupby(g[1:])['rides'].transform('sum') if len(g) > 1 else hourly.rides / hourly.rides.sum()
                fig = px.line(hourly, x='hour', y='rides', color='member_casual' if len(g) > 1 else None, color_discrete_map=COLOR_MAP, markers=True, title='Hourly rental profile', labels={'hour': 'Hour of day', 'rides': 'Share of rentals' if normalize else 'Rentals', 'member_casual': 'Rider type'})
                if normalize:
                    fig.update_yaxes(tickformat='.0%')
                chart(fig)
            with b:
                daytype_groups = (d.dow >= 5).rename('daytype')
                days_per = d.date.groupby(daytype_groups).nunique()
                wk = d.groupby([daytype_groups, 'hour']).size().reset_index(name='rides')
                wk['rides per day'] = wk.rides / wk.daytype.map(days_per)
                wk['daytype'] = wk.daytype.map({True: 'Weekend', False: 'Weekday'})
                chart(px.line(wk, x='hour', y='rides per day', color='daytype', markers=True, title='Average hourly rentals: weekday vs weekend', labels={'hour': 'Hour of day', 'rides per day': 'Rentals per day', 'daytype': 'Day type'}))
            mo = d.groupby(['month', 'hour']).size().reset_index(name='rides')
            if mo.month.nunique() > 1:
                chart(px.line(mo, x='hour', y='rides', color='month', title='Hourly rentals by month', labels={'hour': 'Hour of day', 'rides': 'Rentals', 'month': 'Month'}))

# ---------------------------------------------------------------- stations
@frag
def station_explorer(s, filtered):
    st.markdown('#### Station explorer')
    order = s.sort_values('departures', ascending=False)
    sid = st.selectbox('Search for a station', order.start_station_id.tolist(), format_func=lambda x: str(order.set_index('start_station_id').station.get(x, x)))
    row = order[order.start_station_id == sid].iloc[0]
    m = st.columns(3)
    m[0].metric('Departures', f'{row.departures:,}')
    m[1].metric('Arrivals', f'{row.arrivals:,}')
    m[2].metric('Net flow', f'{row.net_flow:+,}', 'Net inflow' if row.net_flow > 0 else ('Net outflow' if row.net_flow < 0 else 'Balanced'), delta_color='off')
    out = filtered[filtered.start_station_id == sid]
    inc = filtered[filtered.end_station_id == sid]
    h = out.groupby('hour').size().reindex(range(24), fill_value=0).rename('Departures').to_frame()
    if 'ended_at' in inc:
        h['Arrivals'] = pd.to_datetime(inc.ended_at).dt.hour.value_counts().reindex(range(24), fill_value=0)
    chart(px.line(h.reset_index(), x='hour', y=list(h.columns), markers=True, title='Departures and arrivals by hour'), 320)
    c1, c2 = st.columns(2)
    with c1:
        dest = top_counts(out.end_station_name)
        chart(px.bar(dest, x='rides', y='station', orientation='h', title='Where riders go from here'), 340)
    with c2:
        orig = top_counts(inc.start_station_name)
        chart(px.bar(orig, x='rides', y='station', orientation='h', title='Where riders come from'), 340)


if stations.open:
    with stations:
        st.header('Station activity and trip imbalance')
        if cur is None or cur.empty or metadata is None:
            st.info('Station analysis requires cleaned trips with station IDs, names and coordinates.')
        else:
            s = station_info(cur)
            k1, k2, k3 = st.columns([2, 2, 2])
            mode = k1.radio('Color map by', ['Net flow', 'Departures', 'Arrivals'], horizontal=True)
            minimum = k2.slider('Minimum trips per station', 0, 500, 50)
            style = k3.selectbox('Map style', ['carto-positron', 'open-street-map', 'carto-darkmatter'])
            s = s[s.arrivals + s.departures >= minimum]
            mapped = s.dropna(subset=['lat', 'lon'])
            left, right = st.columns([3, 2])
            with left:
                if mapped.empty:
                    st.info('No stations meet the minimum. Lower the slider.')
                else:
                    col = {'Net flow': 'net_flow', 'Departures': 'departures', 'Arrivals': 'arrivals'}[mode]
                    lim = max(mapped.net_flow.abs().quantile(.98), 1)
                    fig = px.scatter_map(mapped, lat='lat', lon='lon', color=col, size=(mapped.arrivals + mapped.departures).clip(lower=1), size_max=22, hover_name='station', hover_data={'departures': True, 'arrivals': True, 'net_flow': True, 'lat': False, 'lon': False},
                                         color_continuous_scale=FLOW_SCALE if mode == 'Net flow' else [[0, '#E3EEF0'], [1, BAY]],
                                         range_color=[-lim, lim] if mode == 'Net flow' else None, map_style=style, zoom=10.5, title='Station activity')
                    chart(fig, 560)
                    st.caption('Net flow = arrivals − departures. Orange stations lose bikes, teal stations gain them. It measures recorded trip imbalance, not inventory or stockouts.')
            with right:
                tb, td, ts = st.tabs(['Busiest', 'Biggest drains', 'Biggest sinks'])
                cfg = lambda col: {'station': 'Station', col: st.column_config.ProgressColumn(col.replace('_', ' ').title(), min_value=0, max_value=int(max(1, s[col].abs().max())) if not s.empty else 1, format='%d')}
                with tb:
                    st.dataframe(s.nlargest(15, 'departures')[['station', 'departures']], hide_index=True, column_config=cfg('departures'), width='stretch')
                with td:
                    x = s[s.net_flow < 0].nsmallest(15, 'net_flow')[['station', 'net_flow']].assign(net_flow=lambda z: -z.net_flow)
                    st.dataframe(x, hide_index=True, column_config=cfg('net_flow'), width='stretch')
                with ts:
                    st.dataframe(s[s.net_flow > 0].nlargest(15, 'net_flow')[['station', 'net_flow']], hide_index=True, column_config=cfg('net_flow'), width='stretch')
                st.download_button('Download station table', s.to_csv(index=False), 'stations.csv', 'text/csv')
            if not s.empty:
                station_explorer(s, cur)

# ---------------------------------------------------------------- forecasting
def available_models():
    names = ['Historical Average']
    ml = OUT / '05_final_model.joblib'
    if ml.is_file():
        try:
            artifact = load_ml(ml, ml.stat().st_mtime_ns)
            if not isinstance(artifact, dict) or artifact.get('model') is not None:
                estimator = artifact['model'] if isinstance(artifact, dict) else artifact
                label = artifact.get('name', type(estimator).__name__) if isinstance(artifact, dict) else type(estimator).__name__
                label = {'HistGradientBoostingRegressor': 'Gradient Boosting', 'RandomForestRegressor': 'Random Forest', 'LinearRegression': 'Linear Regression'}.get(label, label)
                if label not in names:
                    names.append(label)
        except Exception as e:
            st.warning(f'Saved ML model unavailable: {e}')
    return names


@frag
def forecast_section(hp, metadata):
    try:
        hv = hp.stat().st_mtime_ns
        hourly = load_hourly(hp, hv)
        test = hourly.loc[hourly.hour_start.ge(START) & hourly.hour_start.lt(END),
                          ['start_station_id', 'hour_start', 'rides']]
        if test.empty:
            raise ValueError('No October test rows found.')
        names = available_models()
        labels = {} if metadata is None else metadata.set_index('start_station_id').station.to_dict()
        c1, c2, c3 = st.columns([2, 2, 1.3])
        models = c1.multiselect('Models to compare', names, default=names[:2])
        order = test.groupby('start_station_id', observed=True).rides.sum().sort_values(ascending=False).index.tolist()
        station = c2.selectbox('Station (busiest first)', order, format_func=lambda x: f'{labels.get(x, x)} ({x})')
        dates = test.hour_start.dt.date
        busiest = test.groupby(dates).rides.sum().idxmax()
        day = c3.date_input('Date', busiest, min_value=dates.min(), max_value=dates.max())
        if not models:
            st.info('Pick at least one model to see predictions.')
            return
        av = art_version()
        preds = {m: day_predictions(m, day, str(hp), hv, av) for m in models}
        sl = {m: p[p.start_station_id == station] for m, p in preds.items()}
        first = sl[models[0]]
        if first.empty:
            st.info('This station has no rows on that date. Try another date.')
            return
        plot = first[['hour_start', 'hour', 'rides']].rename(columns={'rides': 'Actual'}).reset_index(drop=True)
        for m in models:
            plot[m] = sl[m].Predicted.to_numpy()
        hrs = plot.hour.tolist()
        hour = st.select_slider('Hour to inspect', options=hrs, value=int(plot.loc[plot.Actual.idxmax(), 'hour']), format_func=lambda h: f'{h:02d}:00') if len(hrs) > 1 else hrs[0]
        sel = plot[plot.hour == hour].iloc[0]

        cols = st.columns(len(models) + 1)
        cols[0].metric('Recorded rentals', int(sel.Actual))
        for i, m in enumerate(models, 1):
            cols[i].metric(m, f'{sel[m]:.2f}', f'{sel[m] - sel.Actual:+.2f} vs recorded', delta_color='off')

        fig = go.Figure(go.Bar(x=plot.hour_start, y=plot.Actual, name='Actual', marker_color=FOG, opacity=.55))
        palette = [BAY, ORANGE, '#5B8DB8']
        for i, m in enumerate(models):
            fig.add_scatter(x=plot.hour_start, y=plot[m], name=m, mode='lines+markers', line=dict(color=palette[i % 3], width=3))
        fig.add_shape(type='line', x0=sel.hour_start, x1=sel.hour_start, y0=0, y1=1, yref='paper', line=dict(color=INK, dash='dot'))
        fig.update_layout(title=f'{labels.get(station, station)} on {day:%a %b %d}', yaxis_title='Rentals per hour', barmode='overlay')
        chart(fig, 400)

        score = pd.DataFrame([{'Model': m, 'MAE (this station, day)': (sl[m].Predicted - sl[m].rides).abs().mean(), 'MAE (all stations, day)': (preds[m].Predicted - preds[m].rides).abs().mean()} for m in models])
        st.dataframe(score.round(3), hide_index=True, width='stretch')

        st.markdown('#### Citywide demand')
        v1, v2 = st.columns([2, 1])
        map_model = v1.selectbox('Model for the map', models)
        animate = v2.toggle('Animate the whole day', value=False)
        city = preds[map_model].copy()
        city['station'] = city.start_station_id.map(labels).fillna(city.start_station_id)
        if not animate:
            city = city[city.hour == hour]
        if metadata is not None:
            geo = city.merge(metadata[['start_station_id', 'lat', 'lon']], on='start_station_id', how='left').dropna(subset=['lat', 'lon'])
            if not geo.empty:
                geo = geo.sort_values('hour')
                vmax = max(float(geo.Predicted.max()), 1)
                fig = px.scatter_map(geo, lat='lat', lon='lon', color='Predicted', size=geo.Predicted.clip(lower=.2), size_max=24, hover_name='station', hover_data={'rides': True, 'lat': False, 'lon': False}, animation_frame='hour' if animate else None,
                                     color_continuous_scale=[[0, '#E3EEF0'], [1, ORANGE]], range_color=[0, vmax], map_style='carto-positron', zoom=10.5, title='Predicted demand by station' + ('' if animate else f' at {hour:02d}:00'))
                chart(fig, 520)
        top = city[city.hour == hour].nlargest(15, 'Predicted')[['station', 'Predicted', 'rides']].rename(columns={'rides': 'Actual'})
        st.dataframe(top, hide_index=True, width='stretch', column_config={'Predicted': st.column_config.ProgressColumn('Predicted', min_value=0, max_value=float(max(1, top.Predicted.max())), format='%.2f')})
    except Exception as e:
        st.error(f'Forecast unavailable: {e}')


hp = DATA / 'baywheels_model_ready.csv.gz'
if not hp.is_file():
    hp = DATA / 'baywheels_model_ready.csv'

if forecast.open:
    with forecast:
        st.header('Hourly rental forecasts')
        st.caption('One-hour-ahead predictions use recorded earlier-hour lag values. This is not a live or multi-step future forecast. Recorded rentals are a proxy for demand.')
        if not hp.is_file():
            st.info('Add data/baywheels_model_ready.csv.gz or run notebook 04 to generate the CSV.')
        else:
            forecast_section(hp, metadata)

# ---------------------------------------------------------------- performance
def read_results(split):
    frames = []
    for prefix in ['05']:
        path = OUT / f'{prefix}_{split}_results.csv'
        if not path.is_file():
            continue
        frame = pd.read_csv(path).rename(columns={'R2': 'R²', 'R^2': 'R²'})
        if not {'Model', 'MAE'}.issubset(frame.columns):
            st.warning(f'{path.name} is missing Model or MAE.')
            continue
        frame['Model'] = frame.Model.astype(str).str.strip()
        frame['Model'] = frame.Model.replace({'HistGradientBoostingRegressor': 'Gradient Boosting', 'RandomForestRegressor': 'Random Forest', 'LinearRegression': 'Linear Regression'})
        for col in ['MAE', 'RMSE', 'R²']:
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors='coerce')
        frame['Source'] = prefix
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    res = pd.concat(frames, ignore_index=True).dropna(subset=['MAE'])
    res['Baseline'] = res.Model.str.contains(r'historical|baseline|^average$', case=False, regex=True)
    res.loc[res.Baseline, 'Model'] = 'Historical Average'
    return res.drop_duplicates('Model').sort_values('MAE').reset_index(drop=True)


if performance.open:
    with performance:
        st.header('Model evaluation')
        st.caption('Three trained ML models were evaluated against a historical benchmark. MAE is the primary selection metric.')
        split = st.radio('Evaluation period', ['validation', 'test'], index=1, horizontal=True,
                         format_func=lambda x: 'September · Validation' if x == 'validation' else 'October · Test')
        res = read_results(split)
        if res.empty:
            st.info(f'No valid saved {split} results. Run notebook 05.')
        else:
            ml = res[~res.Baseline]
            baseline = res[res.Baseline]
            overall = res.iloc[0]
            best = ml.iloc[0] if not ml.empty else None
            base = baseline.iloc[0] if not baseline.empty else None
            k = st.columns(3)
            validation = read_results('validation')
            candidates = validation[~validation.Baseline] if not validation.empty else validation
            selected = candidates.iloc[0] if not candidates.empty else None
            k[0].metric('Selected ML model', str(selected.Model) if selected is not None else 'Unavailable')
            k[1].metric('Historical baseline MAE', f'{base.MAE:.3f}' if base is not None else 'Unavailable')
            k[2].metric('Lowest MAE overall', str(overall.Model), f'MAE: {overall.MAE:.3f}', delta_color='off')
            if selected is not None:
                st.markdown(f"**Model selection:** {selected.Model} achieved the lowest validation MAE among the {len(candidates)} trained ML models and was selected for final testing.")
            if best is not None and base is not None:
                if base.MAE < best.MAE:
                    st.caption(f"The Historical Average baseline achieved a lower {split} MAE than {best.Model}.")
                elif base.MAE > best.MAE:
                    st.caption(f"{best.Model} achieved a lower {split} MAE than the Historical Average baseline.")
                else:
                    st.caption("The trained model and historical baseline achieved equal MAE.")
            metrics = [c for c in ['MAE', 'RMSE', 'R²'] if c in res and res[c].notna().any()]
            metric = st.radio('Compare metric', metrics, horizontal=True)
            descriptions = {'MAE': 'Mean absolute error (rentals/hour)', 'RMSE': 'Root mean squared error (rentals/hour)', 'R²': 'R² (variance explained)'}
            ranked = res.dropna(subset=[metric]).sort_values(metric, ascending=metric != 'R²')
            ranked = ranked.assign(Type=np.where(ranked.Baseline, 'Historical baseline', 'Trained ML model'))
            fig = px.bar(ranked, x=metric, y='Model', color='Type', orientation='h', text_auto='.3f',
                         color_discrete_map={'Historical baseline': FOG, 'Trained ML model': BAY},
                         title=descriptions[metric], labels={'Model': '', metric: descriptions[metric]})
            fig.update_yaxes(autorange='reversed')
            fig.update_traces(textposition='outside', cliponaxis=False)
            chart(fig, max(320, 100 + 55 * len(ranked)))
            st.caption('Higher is better for R²; lower is better for MAE and RMSE.')
            display = res[['Model', *metrics]].copy()
            display.insert(1, 'Type', np.where(res.Baseline, 'Baseline', 'Trained ML'))
            st.dataframe(display.round(3), hide_index=True, width='stretch')
            st.download_button('Download evaluation results', display.to_csv(index=False), f'{split}_comparison.csv', 'text/csv')
            st.caption('Only models with saved results for this period are shown. Test rankings are descriptive, not a new model-selection step.')
        imgs = [(f, t) for f, t in [('05_feature_importance.png', 'Traditional ML feature importance'), ('05_actual_vs_predicted.png', 'Notebook 05 forecast example'), ('05_hourly_errors.png', 'Notebook 05 hourly error analysis')] if (FIG / f).is_file()]
        if imgs:
            with st.expander('Diagnostic figures from the notebooks', expanded=False):
                cols = st.columns(2)
                for i, (f, t) in enumerate(imgs):
                    cols[i % 2].image(str(FIG / f), caption=t)

# ---------------------------------------------------------------- operational priorities
@st.cache_data(show_spinner=False, max_entries=16)
def recent_arrivals(path, version, cutoff, _trips):
    ended = _trips.ended_at
    mask = ended.ge(cutoff - pd.Timedelta(hours=3)) & ended.lt(cutoff)
    counts = _trips.loc[mask, 'end_station_id'].value_counts()
    counts.index = counts.index.astype(str)
    return counts.div(3)

if balance.open:
    with balance:
        st.header('Station rebalancing priorities')
        st.caption('Historical October replay · Forecast departures minus recent hourly arrivals. This is an imbalance proxy, not a stockout or full-dock probability.')
        if not hp.is_file():
            st.info('Add data/baywheels_model_ready.csv.gz or run notebook 04 to generate the CSV.')
        elif trips is None or not {'ended_at', 'end_station_id'}.issubset(trips.columns):
            st.info('Rebalancing requires cleaned trips with ended_at and end_station_id.')
        else:
            try:
                a,b,c = st.columns(3)
                bd = a.date_input('Replay date', START.date(), min_value=START.date(), max_value=(END-pd.Timedelta(days=1)).date(), key='balance_date')
                bh = b.slider('Forecast hour', 0, 23, 17, key='balance_hour')
                bm = c.selectbox('Forecast method', available_models(), key='balance_model')
                cutoff = pd.Timestamp(bd) + pd.Timedelta(hours=bh)
                rows = day_predictions(bm, bd, str(hp), hp.stat().st_mtime_ns, art_version())
                rows = rows[rows.hour == bh].copy()
                arrivals = recent_arrivals(path, path.stat().st_mtime_ns, cutoff, trips)
                rows['Recent arrivals/hour'] = rows.start_station_id.map(arrivals).fillna(0).astype(float)
                rows['Estimated imbalance'] = rows.Predicted - rows['Recent arrivals/hour']
                labels = {} if metadata is None else metadata.set_index('start_station_id').station.to_dict()
                rows['Station'] = rows.start_station_id.map(labels).fillna(rows.start_station_id)
                direction = st.radio('Priority direction', ['Potential depletion', 'Potential accumulation'], horizontal=True)
                sign = 1 if direction == 'Potential depletion' else -1
                rows = rows[rows['Estimated imbalance'] * sign > 0].copy()
                rows['Priority'] = rows['Estimated imbalance'].abs()
                n = st.slider('Stations to display', 5, 50, 15, key='balance_n')
                top = rows.nlargest(n, 'Priority')
                chart(px.bar(top.sort_values('Priority'), x='Priority', y='Station', orientation='h', title=direction + ' priorities', labels={'Priority':'Estimated rentals per hour imbalance'}), max(360, n*25))
                table = top[['Station','start_station_id','Predicted','Recent arrivals/hour','Estimated imbalance']].rename(columns={'Predicted':'Forecast departures','start_station_id':'Station ID'})
                st.dataframe(table.round(2), hide_index=True, width='stretch')
                st.download_button('Download priorities', table.to_csv(index=False), 'rebalancing_priorities.csv', 'text/csv')
                st.caption('Arrival proxy: mean arrivals in the three hours strictly before the forecast hour. No future arrivals or inventory are used. Positive imbalance suggests depletion pressure; negative suggests accumulation pressure.')
            except Exception as e:
                st.warning(f'Rebalancing view unavailable: {e}')

# ---------------------------------------------------------------- rider and bike profiles
if segments.open:
    with segments:
        st.header('Rider and bike insights')
        if cur is None or cur.empty or not {'rideable_type','member_casual'}.issubset(cur.columns):
            st.info('Select historical trips with rider and bike categories.')
        else:
            d = cur
            mode = st.radio('Compare by', ['Bike type','Rider type'], horizontal=True, key='segment_mode')
            field = 'rideable_type' if mode == 'Bike type' else 'member_casual'
            other = 'member_casual' if field == 'rideable_type' else 'rideable_type'
            def pretty(v): return str(v).replace('_',' ').title()
            for group, label in [('month','Month'),(other,pretty(other)),('hour','Hour')]:
                agg = d.groupby([group,field], observed=True).size().reset_index(name='Rides')
                agg['Share'] = agg.Rides / agg.groupby(group, observed=True).Rides.transform('sum')
                agg[field] = agg[field].map(pretty)
                fig = px.bar(agg,x=group,y='Share',color=field,title=f'{mode} share by {label.lower()}',labels={group:label,field:mode})
                fig.update_yaxes(tickformat='.0%'); chart(fig,330)
            summary = d.groupby(field,observed=True).agg(Rides=('hour','size'),Median_duration=('duration_min','median'))
            summary['Peak hour'] = d.groupby([field,'hour'],observed=True).size().groupby(level=0,observed=True).idxmax().map(lambda x:x[1])
            summary['Weekend share'] = d.dow.ge(5).groupby(d[field],observed=True).mean()
            if {'start_lat','start_lng','end_lat','end_lng'}.issubset(d.columns):
                lat1,lon1,lat2,lon2 = [np.radians(d[c].to_numpy(dtype='float32')) for c in ['start_lat','start_lng','end_lat','end_lng']]
                a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
                km = pd.Series(6371*2*np.arcsin(np.sqrt(np.clip(a,0,1))),index=d.index)
                summary['Median straight-line km'] = km.groupby(d[field],observed=True).median()
            summary.index = summary.index.map(pretty)
            st.dataframe(summary.rename(columns={'Median_duration':'Median duration (min)'}).round(3),width='stretch')
            st.caption('Distance is straight-line displacement between trip endpoints, not actual cycling distance. Rider categories are aggregate groups, not individual conversion predictions.')
            if 'start_station_name' in d:
                top = d.groupby([field,'start_station_name'],observed=True).size().reset_index(name='Rides').sort_values('Rides',ascending=False).groupby(field,observed=True).head(5)
                top[field] = top[field].map(pretty)
                chart(px.bar(top,x='Rides',y='start_station_name',color=field,orientation='h',facet_col=field,title='Top departure stations by group',labels={'start_station_name':'Station',field:mode}),420)

# ---------------------------------------------------------------- optional weather retrieval
@st.cache_data(ttl=86400,show_spinner='Fetching historical weather...')
def fetch_weather(start,end):
    import json
    from urllib.parse import urlencode
    from urllib.request import urlopen
    params = dict(latitude=37.7749,longitude=-122.4194,start_date=str(start),end_date=str(end),daily='temperature_2m_mean,precipitation_sum',timezone='America/Los_Angeles',temperature_unit='fahrenheit',precipitation_unit='inch')
    with urlopen('https://archive-api.open-meteo.com/v1/archive?'+urlencode(params),timeout=20) as response:
        data=json.load(response)['daily']
    return pd.DataFrame({'date':pd.to_datetime(data['time']),'Temperature (°F)':data['temperature_2m_mean'],'Rain / precipitation (in)':data['precipitation_sum']})

if weather.open:
    with weather:
        st.header('Weather and ridership')
        st.caption('Exploratory comparison using San Francisco weather from Open-Meteo. Weather was not a training feature; associations do not establish causation.')
        if cur is None or cur.empty:
            st.info('Select historical rides first.')
        elif st.checkbox('Load historical weather from Open-Meteo',key='weather_load'):
            try:
                w=fetch_weather(lo,hi)
                daily=cur.groupby('date').size().rename('Rides').reset_index().merge(w,on='date',how='left')
                fig=go.Figure(go.Bar(x=daily.date,y=daily.Rides,name='Rides',marker_color=BAY))
                metric=st.radio('Weather overlay',['Temperature (°F)','Rain / precipitation (in)'],horizontal=True)
                fig.add_scatter(x=daily.date,y=daily[metric],name=metric,yaxis='y2',line=dict(color=ORANGE))
                fig.update_layout(title='Daily rides and weather',yaxis_title='Rides',yaxis2=dict(title=metric,overlaying='y',side='right'))
                chart(fig,440)
                chart(px.scatter(daily,x=metric,y='Rides',hover_data=['date'],title='Weather and daily ridership'),350)
                st.caption('Only dates with matching filtered trips are shown. A single San Francisco weather location represents the broader service area approximately.')
            except Exception as e:
                st.warning(f'Weather service unavailable: {e}')

if about.open:
    with about:
            st.header('Data and methodology')
            st.markdown('**Source:** [Lyft Bay Wheels system data](https://www.lyft.com/bikes/bay-wheels/system-data), May–October 2026.')
            st.markdown('**Pipeline:** Notebook 01 prepares trip files; 02 cleans trips; 03 explores patterns; 04 constructs hourly station-level features; 05 trains and evaluates models. The dashboard uses the cleaned and model-ready outputs.')
            st.dataframe(pd.DataFrame({'Period':['May–August','September','October'],'Purpose':['Training','Validation / model selection','Held-out testing']}),hide_index=True,width='stretch')
            st.markdown('**Models:** Linear Regression, Random Forest and Gradient Boosting, compared against a station/day/hour historical average. Gradient Boosting was selected by validation MAE. Final testing uses October after refitting on May–September.')
            st.markdown('**Predictors:** Hour, weekday, month, weekend indicator and rental lags of 1, 24 and 168 hours. Station identity is used by the baseline but not directly by trained ML models.')
            st.markdown('**Limitations:** Recorded rentals proxy demand; unmet demand, live inventory and station capacity are unavailable. Forecasts replay historical one-hour-ahead predictions using observed past rentals. Weather and rebalancing are exploratory additions, not validated model outputs.')
            st.subheader('What drives predictions?')
            if (FIG/'05_feature_importance.png').is_file():
                st.image(str(FIG/'05_feature_importance.png'),caption='Saved permutation feature importance from notebook 05')
                st.caption('Permutation importance measures the increase in prediction error when a feature is shuffled. Larger increases indicate greater reliance; they do not establish causality. Lag features describe recent and recurring rental activity.')
            else:
                st.info('Run notebook 05 to generate the feature importance figure.')
