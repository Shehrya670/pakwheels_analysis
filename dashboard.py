import dash
from dash import dcc, html, Input, Output
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# Load Data
df = pd.read_csv('pakwheels_data.csv')

def clean_data(data):
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])
    data['CC'] = data['CC'].astype(str).str.extract(r'(\d+)').astype(float)
    data['Km_Driven'] = data['Km_Driven'].astype(str).str.replace(' km', '', regex=False).str.replace(',', '', regex=False).str.replace(' ', '', regex=False).astype(float)
    data['Model'] = pd.to_numeric(data['Model'], errors='coerce')
    data = data.dropna(subset=['Model', 'Km_Driven', 'prices', 'Title', 'Engine_type', 'Transmission'])
    data['Brand'] = data['Title'].apply(lambda x: str(x).split()[0] if pd.notnull(x) else 'Unknown')
    data['Car_Age'] = 2026 - data['Model']
    
    mask_crore = (data['prices'] < 10) & (data['CC'] >= 1500) & (data['Model'] >= 2005)
    data.loc[mask_crore, 'prices'] = data.loc[mask_crore, 'prices'] * 100
    
    mask_million = (data['prices'] < 5) & (data['CC'] <= 1300) & (data['Model'] >= 2015)
    data.loc[mask_million, 'prices'] = data.loc[mask_million, 'prices'] * 10
    
    return data

df = clean_data(df)

app = dash.Dash(__name__, title="PakWheels Analytics")
server = app.server

plotly_template = "plotly_white"
chart_bg = "#ffffff"

app.layout = html.Div(className='app-container', children=[
    # Sidebar
    html.Div(className='sidebar', children=[
        html.Div(className='brand-logo', children=[
            html.H1("PakWheels"),
            html.P("Market Intelligence")
        ]),
        
        html.Div(className='control-group', children=[
            html.Label("Brand Filter"),
            dcc.Dropdown(
                id='brand-filter',
                options=[{'label': i, 'value': i} for i in np.append(['All'], sorted(df['Brand'].unique()))],
                value='All',
                clearable=False,
                className='custom-dropdown'
            )
        ]),
        
        html.Div(className='control-group', style={'marginTop': '20px'}, children=[
            html.Label("Transmission"),
            dcc.Dropdown(
                id='transmission-filter',
                options=[{'label': i, 'value': i} for i in np.append(['All'], sorted(df['Transmission'].unique()))],
                value='All',
                clearable=False,
                className='custom-dropdown'
            )
        ]),
        
        html.Div(className='control-group', style={'marginTop': '20px'}, children=[
            html.Label("Engine Type"),
            dcc.Dropdown(
                id='engine-filter',
                options=[{'label': i, 'value': i} for i in np.append(['All'], sorted(df['Engine_type'].unique()))],
                value='All',
                clearable=False,
                className='custom-dropdown'
            )
        ]),
        
        html.Div(className='control-group', style={'marginTop': '20px', 'marginBottom': '20px'}, children=[
            html.Label("Model Year Range"),
            dcc.RangeSlider(
                id='year-filter',
                min=int(df['Model'].min()),
                max=int(df['Model'].max()),
                step=1,
                value=[1990, int(df['Model'].max())], # Default 1990 to hide extreme outliers visually
                marks={1990: '1990', int(df['Model'].max()): str(int(df['Model'].max()))},
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ]),
        
        html.Div(className='sidebar-footer', children=[
            html.P("© 2026 Analytics Dashboard. Proprietary algorithms active.")
        ])
    ]),
    
    # Main Content
    html.Div(className='main-content', children=[
        
        html.Div(className='page-header', children=[
            html.H2("Market Overview"),
            html.P("Historical data and predictive pricing analytics.")
        ]),
        
        # Header Stats
        html.Div(className='kpi-grid', children=[
            html.Div(className='kpi-card', children=[
                html.P("Total Listings"),
                html.H2(id='kpi-total', children="")
            ]),
            html.Div(className='kpi-card', children=[
                html.P("Average Asking Price"),
                html.H2(id='kpi-price', children="")
            ]),
            html.Div(className='kpi-card', children=[
                html.P("Average Mileage"),
                html.H2(id='kpi-km', children="")
            ]),
            html.Div(className='kpi-card', children=[
                html.P("Top Market Model"),
                html.H2(id='kpi-brand', children="")
            ]),
            # New Engineered KPIs
            html.Div(className='kpi-card', children=[
                html.P("Total Inventory Value"),
                html.H2(id='kpi-value', children="")
            ]),
            html.Div(className='kpi-card', children=[
                html.P("Average Vehicle Age"),
                html.H2(id='kpi-age', children="")
            ]),
            html.Div(className='kpi-card', children=[
                html.P("Dominant Engine"),
                html.H2(id='kpi-engine', children="")
            ]),
            html.Div(className='kpi-card', children=[
                html.P("Average Engine Capacity"),
                html.H2(id='kpi-cc', children="")
            ])
        ]),
        
        # Charts
        html.Div(className='chart-grid', children=[
            # Wide chart
            html.Div(className='card wide-card', children=[
                html.Div("Market Trend: Price vs. Inventory Volume", className='chart-header'),
                dcc.Graph(id='price-trend-chart', style={'height': '400px'})
            ]),
            
            # Standard charts
            html.Div(className='card', children=[
                html.Div("Price Distribution (Lacs)", className='chart-header'),
                dcc.Graph(id='price-dist-chart', style={'height': '300px'})
            ]),
            html.Div(className='card', children=[
                html.Div("Mileage vs. Price Correlation", className='chart-header'),
                dcc.Graph(id='price-km-scatter', style={'height': '300px'})
            ]),
            html.Div(className='card', children=[
                html.Div("Transmission Share", className='chart-header'),
                dcc.Graph(id='brand-pie-chart', style={'height': '300px'})
            ])
        ])
    ])
])

@app.callback(
    [Output('kpi-total', 'children'), Output('kpi-price', 'children'),
     Output('kpi-km', 'children'), Output('kpi-brand', 'children'),
     Output('kpi-value', 'children'), Output('kpi-age', 'children'),
     Output('kpi-engine', 'children'), Output('kpi-cc', 'children'),
     Output('price-dist-chart', 'figure'), Output('price-trend-chart', 'figure'),
     Output('price-km-scatter', 'figure'), Output('brand-pie-chart', 'figure')],
    [Input('brand-filter', 'value'),
     Input('transmission-filter', 'value'),
     Input('engine-filter', 'value'),
     Input('year-filter', 'value')]
)
def update_dashboard(selected_brand, selected_transmission, selected_engine, selected_years):
    # Apply all active filters sequentially
    filtered_df = df.copy()
    
    if selected_brand != 'All':
        filtered_df = filtered_df[filtered_df['Brand'] == selected_brand]
        
    if selected_transmission != 'All':
        filtered_df = filtered_df[filtered_df['Transmission'] == selected_transmission]
        
    if selected_engine != 'All':
        filtered_df = filtered_df[filtered_df['Engine_type'] == selected_engine]
        
    filtered_df = filtered_df[(filtered_df['Model'] >= selected_years[0]) & (filtered_df['Model'] <= selected_years[1])]
    
    # KPIs
    kpi_total = f"{len(filtered_df):,}"
    kpi_price = f"Rs {filtered_df['prices'].mean():.1f} Lac" if len(filtered_df) > 0 else "0"
    kpi_km = f"{filtered_df['Km_Driven'].mean():,.0f} km" if len(filtered_df) > 0 else "0"
    kpi_brand = filtered_df['Brand'].mode()[0] if selected_brand == 'All' and len(filtered_df) > 0 else (filtered_df['Title'].apply(lambda x: " ".join(str(x).split()[1:3])).mode()[0] if len(filtered_df) > 0 else "-")
    
    # New Engineered KPIs
    total_val_lacs = filtered_df['prices'].sum() if len(filtered_df) > 0 else 0
    kpi_value = f"Rs {total_val_lacs/100:.1f} Cr" if total_val_lacs >= 100 else f"Rs {total_val_lacs:.1f} Lac"
    
    kpi_age = f"{filtered_df['Car_Age'].mean():.1f} Yrs" if len(filtered_df) > 0 else "0"
    kpi_engine = filtered_df['Engine_type'].mode()[0] if len(filtered_df) > 0 else "-"
    kpi_cc = f"{filtered_df['CC'].mean():,.0f} cc" if len(filtered_df) > 0 else "0"
    
    # Base layout
    layout_opts = dict(template=plotly_template, plot_bgcolor=chart_bg, paper_bgcolor=chart_bg, 
                       margin=dict(l=20, r=20, t=20, b=20), font=dict(family="Inter", color="#475569"))
    
    # 1. Price & Volume Trend (Dual-Axis)
    trend_df = filtered_df.groupby('Model').agg(
        prices=('prices', 'mean'),
        volume=('prices', 'count')
    ).reset_index().sort_values('Model')
    
    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add Volume Bars (Secondary Y)
    fig_trend.add_trace(
        go.Bar(x=trend_df['Model'], y=trend_df['volume'], name="Inventory Volume", marker_color='#cbd5e1', opacity=0.4),
        secondary_y=True,
    )
    
    # Add Price Line (Primary Y)
    fig_trend.add_trace(
        go.Scatter(x=trend_df['Model'], y=trend_df['prices'], mode='lines', name='Historical Average Price', line=dict(color='#2563eb', width=3)),
        secondary_y=False,
    )
    
    # Add Forecast
    recent = trend_df[trend_df['Model'] >= 2000].dropna()
    if len(recent) > 5:
        try:
            p = np.poly1d(np.polyfit(recent['Model'], np.log(recent['prices']), 1))
            fy = np.array(range(int(recent['Model'].max()), int(recent['Model'].max()) + 5))
            fig_trend.add_trace(go.Scatter(x=fy, y=np.exp(p(fy)), mode='lines', name='Forecasted Trend', line=dict(color='#94a3b8', width=2, dash='dash')), secondary_y=False)
        except: pass

    fig_trend.update_layout(**layout_opts, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor='rgba(255,255,255,0.8)'), hovermode="x unified")
    fig_trend.update_yaxes(title_text="Average Price (Lacs)", secondary_y=False, title_font=dict(color="#2563eb"))
    fig_trend.update_yaxes(title_text="Number of Listings", secondary_y=True, showgrid=False, title_font=dict(color="#64748b"))
    
    # 2. Dist
    fig_dist = px.histogram(filtered_df, x='prices', nbins=40, color_discrete_sequence=['#60a5fa'])
    fig_dist.update_layout(**layout_opts, xaxis_title="", yaxis_title="")
    
    # 3. Scatter
    fig_scatter = px.scatter(filtered_df, x='Km_Driven', y='prices', color='Transmission', color_discrete_sequence=['#2563eb', '#64748b'], opacity=0.6)
    fig_scatter.update_layout(**layout_opts, xaxis_title="Km Driven", yaxis_title="Price", legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99, bgcolor='rgba(255,255,255,0.8)'))
    
    # 4. Pie
    if selected_brand == 'All':
        bc = df['Brand'].value_counts().head(5).reset_index()
        fig_pie = px.pie(bc, names='Brand', values='count', hole=0.6, color_discrete_sequence=['#1e3a8a', '#2563eb', '#3b82f6', '#60a5fa', '#93c5fd'])
    else:
        tc = filtered_df['Transmission'].value_counts().reset_index()
        fig_pie = px.pie(tc, names='Transmission', values='count', hole=0.6, color_discrete_sequence=['#2563eb', '#94a3b8'])
    fig_pie.update_traces(textposition='inside', textinfo='percent+label', showlegend=False)
    fig_pie.update_layout(**layout_opts)
    
    return kpi_total, kpi_price, kpi_km, kpi_brand, kpi_value, kpi_age, kpi_engine, kpi_cc, fig_dist, fig_trend, fig_scatter, fig_pie

if __name__ == '__main__':
    app.run(debug=True, port=8050)
