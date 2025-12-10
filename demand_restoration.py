import pandas as pd
import numpy as np
import datetime
import warnings
warnings.filterwarnings('ignore')

def generate_data(DR_PARAMETERS : dict, TGT_VAR_CONFIG : dict,
                  IB_MAX_DT : datetime.datetime, IB_UPDATE_HISTORY_DEPTH : int,
                 IB_HIST_START_DT : datetime.datetime, IB_HIST_END_DT : datetime.datetime,
                 hierarchies : dict, STOCK : pd.DataFrame, PROMO : pd.DataFrame,
                  PRODUCT_ATTR : pd.DataFrame) -> (pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame):
    """
    Function generating input data
    
    Parameters
    ----------
    DR_PARAMETERS : dict
        Configuration parameters used within the step
    TGT_VAR_CONFIG : dict
        Configuration parameters used within the step
    IB_MAX_DT
        Maximal date which is used for data preparation (e.g. 01/01/2100)
    IB_UPDATE_HISTORY_DEPTH : int
        Number of days of historical information that should be considered within this step running,
        i.e. only dates since (>=) IB_HIST_END_DT -  IB_UPDATE_HISTORY_DEPTH should be used within step
    IB_HIST_START_DT : datetime.datetime
        Minimal date that should be present in Demand Restored
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
    hierarchies : dict
        Dictionary containg matches of key names with the relevant hierarchical tables
    STOCK : pd.DataFrame
        STOCK table
    PROMO : pd.DataFrame
        PROMO table
    PRODUCT_ATTR : pd.DataFrame
        PRODUCT_ATTR table
       
    Returns
    -------
    pd.DataFrame
        SALES table
    pd.DataFrame
        FORECAST_FLAG table
    pd.DataFrame
        RESTORED_DEMAND table
    pd.DataFrame
        PROMO table
    pd.DataFrame
        STOCK table
    """
    # Pull out hierarchy tables
    PRODUCT = hierarchies['PRODUCT']
    LOCATION = hierarchies['LOCATION']
    CUSTOMER = hierarchies['CUSTOMER']
    DISTR_CHANNEL = hierarchies['DISTR_CHANNEL']
    
    # Build synthetic sales data by crossing all dimensions
    SALES = pd.DataFrame()
    SALES['PERIOD_DT'] = pd.date_range(IB_HIST_START_DT, IB_HIST_END_DT)
    product_df = pd.DataFrame(PRODUCT['PRODUCT_ID']).drop_duplicates()
    SALES = pd.merge(SALES, product_df, 'cross')
    location_df = pd.DataFrame(LOCATION['LOCATION_ID']).drop_duplicates()
    SALES = pd.merge(SALES, location_df, 'cross')
    customer_df = pd.DataFrame(CUSTOMER['CUSTOMER_ID']).drop_duplicates()
    SALES = pd.merge(SALES, customer_df, 'cross')
    distr_channel_df = pd.DataFrame(DISTR_CHANNEL['DISTR_CHANNEL_ID']).drop_duplicates()
    SALES = pd.merge(SALES, distr_channel_df, 'cross')
    
    # Add random sales quantities and occasional promos
    SALES['SALES_QTY'] = np.random.randint(1000, size=SALES.shape[0])
    SALES['PROMO_FLG'] = np.random.choice([0, 1], p=[0.8, 0.2], size=SALES.shape[0])
    SALES.loc[SALES['PROMO_FLG'] == 1, 'PROMO_ID'] = np.random.choice(PROMO['PROMO_ID'].tolist())

    # Generate forecast flags (product lifecycle stages)
    FORECAST_FLAG = pd.DataFrame()
    FORECAST_FLAG['PERIOD_START_DT'] = [IB_HIST_START_DT]
    FORECAST_FLAG['PERIOD_END_DT'] = [IB_HIST_START_DT]

    # Create a row for each product/location/customer/channel combo
    for key in hierarchies:
        key_df = hierarchies[key][f"{key}_ID"]
        FORECAST_FLAG = pd.merge(FORECAST_FLAG, key_df, 'cross')

    # Randomly assign lifecycle stages
    FORECAST_FLAG['STATUS'] = np.random.choice(['maturity', 'new', 'end-of-life'], size=FORECAST_FLAG.shape[0])
    # Make sure at least one combination has mature status for testing
    FORECAST_FLAG.loc[(FORECAST_FLAG['PRODUCT_ID'] == PROMO['PRODUCT_ID'][0]) &
                     (FORECAST_FLAG['LOCATION_ID'] == PROMO['LOCATION_ID'][0]) &
                     (FORECAST_FLAG['CUSTOMER_ID'] == PROMO['CUSTOMER_ID'][0]) &
                     (FORECAST_FLAG['DISTR_CHANNEL_ID'] == PROMO['DISTR_CHANNEL_ID'][0]), 'STATUS'] = 'maturity'

    # Generate a synthetic "previous run" of restored demand
    # This simulates what would happen if the algorithm had run before
    RESTORED_DEMAND = pd.DataFrame()
    RESTORED_DEMAND['PERIOD_DT'] = pd.date_range(IB_HIST_START_DT, IB_HIST_END_DT)
    RESTORED_DEMAND = pd.merge(RESTORED_DEMAND, PRODUCT['PRODUCT_ID'], 'cross')
    RESTORED_DEMAND = pd.merge(RESTORED_DEMAND, LOCATION['LOCATION_ID'], 'cross')
    RESTORED_DEMAND = pd.merge(RESTORED_DEMAND, CUSTOMER['CUSTOMER_ID'], 'cross')
    RESTORED_DEMAND = pd.merge(RESTORED_DEMAND, DISTR_CHANNEL['DISTR_CHANNEL_ID'], 'cross')
    
    # Create synthetic sales and restored sales (slightly different to show the effect)
    RESTORED_DEMAND['TGT_QTY'] = abs(np.random.normal(500, 300, RESTORED_DEMAND.shape[0]))
    RESTORED_DEMAND['TGT_QTY_R'] = RESTORED_DEMAND['TGT_QTY'] + np.random.normal(50, 30, RESTORED_DEMAND.shape[0])
    RESTORED_DEMAND['STOCK_QTY'] = abs(np.random.normal(500, 300, RESTORED_DEMAND.shape[0]))
    
    # Add some promo activity
    RESTORED_DEMAND['PROMO_FLG'] = np.random.choice([0, 1], p=[0.8, 0.2], size=RESTORED_DEMAND.shape[0])
    RESTORED_DEMAND['PROMO_TYPE'] = np.nan
    RESTORED_DEMAND.loc[(RESTORED_DEMAND['PRODUCT_ID'] == PROMO['PRODUCT_ID'][0]) &
                     (RESTORED_DEMAND['LOCATION_ID'] == PROMO['LOCATION_ID'][0]) &
                     (RESTORED_DEMAND['CUSTOMER_ID'] == PROMO['CUSTOMER_ID'][0]) &
                     (RESTORED_DEMAND['DISTR_CHANNEL_ID'] == PROMO['DISTR_CHANNEL_ID'][0]), 'PROMO_FLG'] = 1

    RESTORED_DEMAND.loc[RESTORED_DEMAND['PROMO_FLG'] == 1, 'PROMO_TYPE'] = np.random.choice(
        PROMO['PROMO_TYPE'].tolist(), size=(RESTORED_DEMAND['PROMO_FLG'] == 1).sum()
    )

    RESTORED_DEMAND = pd.merge(RESTORED_DEMAND, PROMO[['PROMO_ID', 'PROMO_TYPE']], on='PROMO_TYPE', how='left')

    # Add some deficit flags
    RESTORED_DEMAND['DEFICIT_FLG1'] = np.random.choice([0, 1], p=[0.8, 0.2], size=RESTORED_DEMAND.shape[0])
    RESTORED_DEMAND['DEFICIT_FLG2'] = np.random.choice([0, 1], p=[0.8, 0.2], size=RESTORED_DEMAND.shape[0])

    # Initialize statistical fields
    RESTORED_DEMAND['COUNT_NONDEFICIT_DAYS'] = np.nan
    RESTORED_DEMAND['MEAN'] = np.nan
    RESTORED_DEMAND['STD'] = np.nan

    # Set up stock data with random dates
    STOCK['PERIOD_DT'] = np.random.choice(FORECAST_FLAG['PERIOD_START_DT'], size=STOCK.shape[0])
    STOCK = STOCK.drop_duplicates(subset=['PRODUCT_ID', 'LOCATION_ID', 'PERIOD_DT'])

    # Set promo dates to overlap with our test period
    PROMO['PERIOD_START_DT'] = FORECAST_FLAG['PERIOD_START_DT'][0]
    PROMO['PERIOD_END_DT'] = FORECAST_FLAG['PERIOD_START_DT'][0] + datetime.timedelta(days=30)
    
    # Mark one product as seasonal for testing the seasonal extension logic
    PRODUCT_ATTR.iloc[0, 1:] = ['EA', 1]
    
    return SALES, FORECAST_FLAG, RESTORED_DEMAND, PROMO, STOCK, PRODUCT_ATTR


def prepare_sales_and_demand(FORECAST_FLAG : pd.DataFrame, DR_PARAMETERS : dict, IB_HIST_START_DT : datetime.datetime,
                             IB_HIST_END_DT : datetime.datetime, IB_UPDATE_HISTORY_DEPTH : int, SALES : pd.DataFrame) -> pd.DataFrame:
    """
    Step 3.1
    
    Function preparating sales
    
    Parameters
    ----------
    FORECAST_FLAG : pd.DataFrame
        FORECAST_FLAG table
    DR_PARAMETERS : dict
        Configuration parameters used within the step
    IB_HIST_START_DT : datetime.datetime
        Minimal date that should be present in Demand Restored
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
    IB_UPDATE_HISTORY_DEPTH : int
        Number of days of historical information that should be considered within this step running,
        i.e. only dates since (>=) IB_HIST_END_DT -  IB_UPDATE_HISTORY_DEPTH should be used within step
    SALES
        Sales table
    
    Returns
    -------
    pd.DataFrame
        T1 table
    
    """
    # Filter for active products only (mature status means actively selling)
    df = FORECAST_FLAG[FORECAST_FLAG['STATUS'] == 'maturity']
    
    # Extend lifecycle period by the margin to capture tail effects
    df['PERIOD_END_DT'] = df['PERIOD_END_DT'] + datetime.timedelta(days=DR_PARAMETERS['DR_LIFECYCLE_MARGIN'])
    
    # Make sure we don't go beyond the last known date
    df.loc[df['PERIOD_END_DT'] > pd.to_datetime(
        IB_HIST_END_DT.strftime("%Y-%m-%d")), 'PERIOD_END_DT'] = pd.to_datetime(IB_HIST_END_DT.strftime("%Y-%m-%d")
    )

    # Calculate cutoff dates for incremental updates
    moment = pd.to_datetime((IB_HIST_END_DT - datetime.timedelta(days=IB_UPDATE_HISTORY_DEPTH)).strftime("%Y-%m-%d"))
    moment2 = pd.to_datetime((
        IB_HIST_END_DT - datetime.timedelta(days=IB_UPDATE_HISTORY_DEPTH) - datetime.timedelta(
            days=DR_PARAMETERS['DR_PERIOD_LENGTH'])).strftime("%Y-%m-%d")
    )
    
    # If we're doing a full refresh, keep everything; otherwise filter to recent history
    if IB_UPDATE_HISTORY_DEPTH <= 0:
        df = df  # Full refresh mode
    else:
        # Only process records that touch our update window
        df = df[(df['PERIOD_START_DT'] >= moment) | (df['PERIOD_START_DT'] >= moment2) |
                (df['PERIOD_END_DT'] >= moment2)]

    # Figure out the date range we need to process
    if IB_UPDATE_HISTORY_DEPTH <= 0:
        # Full refresh: start from the beginning minus lookback window
        start_moment = max(df['PERIOD_START_DT'].min(), 
                          IB_HIST_START_DT - datetime.timedelta(days=DR_PARAMETERS['DR_PERIOD_LENGTH']))
    else:
        # Incremental: start from update depth minus lookback window
        start_moment = max(df['PERIOD_START_DT'].min(), 
                          IB_HIST_END_DT - datetime.timedelta(days=max(IB_UPDATE_HISTORY_DEPTH, 0)) - datetime.timedelta(days=DR_PARAMETERS['DR_PERIOD_LENGTH']),
                          IB_HIST_START_DT - datetime.timedelta(days=DR_PARAMETERS['DR_PERIOD_LENGTH']))
    
    end_moment = min(df['PERIOD_END_DT'].max(), IB_HIST_END_DT)
    
    # Break down period ranges into individual daily records
    df_expanded = []
    for _, row in df.iterrows():
        date_range = pd.date_range(
            start=max(row['PERIOD_START_DT'], start_moment),
            end=min(row['PERIOD_END_DT'], end_moment),
            freq='D'
        )
        # Create a row for each day in the period
        for date in date_range:
            row_copy = row.copy()
            row_copy['PERIOD_DT'] = date
            df_expanded.append(row_copy)
    
    df = pd.DataFrame(df_expanded)
    
    # Keep unique combinations of product/location/customer/channel/date
    keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID', 'PERIOD_DT']
    df = df[keys].drop_duplicates()

    # Join with actual sales data
    T1 = pd.merge(df, SALES, how='left', on=keys)
    
    # Standardize the target variable name (could be from different sources)
    if 'SALES_QTY' in T1.columns:
        T1 = T1.rename(columns={'SALES_QTY': 'TGT_QTY'})
    else:
        T1['TGT_QTY'] = 0
    
    # No sales recorded means zero sales, not missing data
    T1['TGT_QTY'] = T1['TGT_QTY'].fillna(0)
    
    # Initialize promo fields - will be populated later if promo data is linked
    if 'PROMO_ID' not in T1.columns:
        T1['PROMO_ID'] = np.nan
    if 'PROMO_FLG' not in T1.columns:
        T1['PROMO_FLG'] = 0
    
    T1['PROMO_TYPE'] = np.nan
    
    return T1


def add_stock_data_and_promo_flag(T1 : pd.DataFrame, STOCK : pd.DataFrame, PROMO : pd.DataFrame, 
                                   TGT_VAR_CONFIG : dict) -> pd.DataFrame:
    """
    Steps 3.2 and 3.3
    Function adding the stock data and promo flag
    
    Parameters
    ----------
    T1 : pd.DataFrame
        T1 table received in the previous step
    STOCK : pd.DataFrame
        STOCK table
    PROMO : pd.DataFrame
        PROMO table
    TGT_VAR_CONFIG : dict
        Configuration parameters used within the step
    
    Returns
    -------
    pd.DataFrame
        T3 table
    """
    ## Step 3.2 - Adding stock data
    STOCK = STOCK.copy()
    STOCK['PERIOD_DT'] = pd.to_datetime(STOCK['PERIOD_DT'])
    
    # Only join stock if it's configured to be linked
    if TGT_VAR_CONFIG.get('link_with_stock', 0) == 1 and not STOCK.empty:
        keys = ['PRODUCT_ID', 'LOCATION_ID', 'PERIOD_DT']
        T2 = pd.merge(T1, STOCK[keys + ['STOCK_QTY']], on=keys, how='left')
        T2['STOCK_QTY'] = T2['STOCK_QTY'].fillna(0)
    else:
        T2 = T1.copy()
        T2['STOCK_QTY'] = np.nan

    ## Step 3.3 - Adding promo flag and type information
    if TGT_VAR_CONFIG.get('link_with_promo', 0) == 1:
        # Process records that already have a promo ID from the sales data
        T2_with_promo = T2[T2['PROMO_ID'].notna()].copy()
        
        if not T2_with_promo.empty and not PROMO.empty:
            join_keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID', 'PROMO_ID']
            T2_with_promo = pd.merge(
                T2_with_promo, 
                PROMO[join_keys + ['PERIOD_START_DT', 'PERIOD_END_DT', 'PROMO_TYPE']], 
                on=join_keys, 
                how='left'
            )
            
            # Make sure the promo was actually active on this date
            T2_with_promo = T2_with_promo[
                (T2_with_promo['PERIOD_DT'] >= T2_with_promo['PERIOD_START_DT']) & 
                (T2_with_promo['PERIOD_DT'] <= T2_with_promo['PERIOD_END_DT'])
            ]
            
            # If there are multiple promos on the same day, aggregate carefully
            group_keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID', 'PERIOD_DT']
            
            agg_dict = {
                'TGT_QTY': 'mean',
                'STOCK_QTY': 'mean',
                'PROMO_FLG': 'max',
                'PROMO_ID': 'max'
            }
            
            T2_with_promo_grouped = T2_with_promo.groupby(group_keys).agg(agg_dict).reset_index()
            
            # Pick the promo type that corresponds to the highest promo ID
            promo_type_map = T2_with_promo.groupby(group_keys).apply(
                lambda x: x.loc[x['PROMO_ID'] == x['PROMO_ID'].max(), 'PROMO_TYPE'].iloc[0] if len(x) > 0 else np.nan
            ).reset_index(name='PROMO_TYPE')
            
            T2_with_promo_grouped = pd.merge(T2_with_promo_grouped, promo_type_map, on=group_keys, how='left')
        else:
            T2_with_promo_grouped = pd.DataFrame()
        
        # Now handle records where promo ID wasn't in the sales data
        # We'll try to find matching promos from the master promo table
        T2_without_promo = T2[T2['PROMO_ID'].isna()].copy()
        
        if not T2_without_promo.empty and not PROMO.empty:
            join_keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID']
            T2_without_promo = pd.merge(
                T2_without_promo,
                PROMO[join_keys + ['PERIOD_START_DT', 'PERIOD_END_DT', 'PROMO_TYPE', 'PROMO_ID']],
                on=join_keys,
                how='left'
            )
            
            # Only keep promos that were active on the transaction date
            T2_without_promo = T2_without_promo[
                (T2_without_promo['PERIOD_DT'] >= T2_without_promo['PERIOD_START_DT']) & 
                (T2_without_promo['PERIOD_DT'] <= T2_without_promo['PERIOD_END_DT'])
            ]
            
            # When multiple promos overlap, pick the most relevant one:
            # 1. Latest start date (most recent promo)
            # 2. If tied, earliest end date (shortest/most specific promo)
            # 3. If still tied, highest promo type
            if not T2_without_promo.empty:
                T2_without_promo = T2_without_promo.sort_values(
                    ['PERIOD_START_DT', 'PERIOD_END_DT', 'PROMO_TYPE'],
                    ascending=[False, True, False]
                )
                group_keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID', 'PERIOD_DT']
                T2_without_promo = T2_without_promo.groupby(group_keys).first().reset_index()
                T2_without_promo = T2_without_promo[group_keys + ['TGT_QTY', 'STOCK_QTY', 'PROMO_FLG', 'PROMO_TYPE', 'PROMO_ID']]
        else:
            T2_without_promo = T2_without_promo[['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID', 'PERIOD_DT', 
                                                   'TGT_QTY', 'STOCK_QTY', 'PROMO_FLG', 'PROMO_TYPE', 'PROMO_ID']]
        
        # Combine records with and without original promo IDs
        T3 = pd.concat([T2_with_promo_grouped, T2_without_promo], ignore_index=True)
    else:
        # Promo data not configured for this target variable, so leave everything blank
        T3 = T2.copy()
        T3['PROMO_ID'] = np.nan
        T3['PROMO_TYPE'] = np.nan
        T3['PROMO_FLG'] = 0
    
    # Step 3.3.5 - Define columns for next steps
    T3['TGT_QTY_R'] = T3['TGT_QTY']
    T3['DEFICIT_FLG1'] = 0
    T3['DEFICIT_FLG2'] = 0
    T3['COUNT_NONDEFICIT_DAYS'] = np.nan
    T3['MEAN'] = np.nan
    T3['STD'] = np.nan
    
    return T3


def primiry_deficit_flg_def(T3 : pd.DataFrame, DR_PARAMETERS : dict) -> pd.DataFrame:
    """
    Step 3.4.1
    Function adding primiry deficit flag
    
    Parameters
    ----------
    T3 : pd.DataFrame
        T3 table received in the previous step
    DR_PARAMETERS : dict
        Configuration parameters used within the step
    
    Returns
    -------
    pd.DataFrame
        T41 table
    """
    # Check if stores were closed by looking at total daily sales
    keys = ['LOCATION_ID', 'PERIOD_DT']
    group = T3.groupby(keys)[['TGT_QTY']].sum().rename(columns={'TGT_QTY' : 'SUM_TGT_QTY'})
    T3 = pd.merge(T3, group, on=keys)
    
    # If total store sales is suspiciously low, mark the store as closed that day
    T3['CLOSED_FLG'] = 1 - (T3['SUM_TGT_QTY'] < DR_PARAMETERS['MIN_SALES_QTY_DAY']).astype(int)
    
    # Primary deficit occurs when both stock and sales are very low (likely out of stock)
    T3['DEFICIT_FLG1'] = ((T3['STOCK_QTY'] < DR_PARAMETERS['DEF_INV_TRSHD']) & 
                          (T3['TGT_QTY'] < DR_PARAMETERS['DEF_QTY_TRSHD'])).astype(int)
    
    T41 = T3
    return T41



def secondary_deficit_flg_def(T41 : pd.DataFrame, IB_HIST_START_DT : datetime.datetime, IB_HIST_END_DT : datetime.datetime,
                             IB_UPDATE_HISTORY_DEPTH : int, HIGH_TURNOVER_TRSHD : float, DR_PARAMETERS : dict):
    """
    Step 3.4.2
    Function adding secondary deficit flag and calculating mean std and count
    
    Parameters
    ----------
    T41 : pd.DataFrame
        T41 table received in the previous step
    IB_HIST_START_DT : datetime.datetime
        Minimal date that should be present in Demand Restored
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
    IB_UPDATE_HISTORY_DEPTH : int
        Number of days of historical information that should be considered within this step running,
        i.e. only dates since (>=) IB_HIST_END_DT -  IB_UPDATE_HISTORY_DEPTH should be used within step
    HIGH_TURNOVER_TRSHD : float
        Parameter
    DR_PARAMETERS : dict
        Configuration parameters used within the step
        
    Returns
    -------
    pd.DataFrame
        T42 table
    """
    # Figure out how far back we need to process
    if IB_UPDATE_HISTORY_DEPTH <= 0:
        start_date = IB_HIST_START_DT
    else:
        start_date = IB_HIST_END_DT - datetime.timedelta(days=IB_UPDATE_HISTORY_DEPTH)

    T42 = T41.copy()
    T42['PERIOD_DT'] = pd.to_datetime(T42['PERIOD_DT'])

    # We need to calculate separate baselines for regular sales vs promo sales
    keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID']
    
    # Group by promo type since promo sales behave differently than regular sales
    T42['PROMO_GROUP'] = T42['PROMO_TYPE'].fillna('REGULAR')
    
    results = []
    
    # Process each product/location/customer/channel/promo-type combination
    for name, group in T42.groupby(keys + ['PROMO_GROUP']):
        group = group.sort_values('PERIOD_DT').copy()
        group = group.set_index('PERIOD_DT')
        
        # For each date, calculate what "normal" demand looks like
        # based on recent non-deficit days
        for date in group.index:
            if date >= start_date:
                # Look back over the specified window
                window_start = date - pd.Timedelta(days=DR_PARAMETERS['DR_PERIOD_LENGTH'] - 1)
                window_data = group.loc[window_start:date]
                
                # Only use days without stock-outs (more reliable baseline)
                non_deficit_data = window_data[window_data['DEFICIT_FLG1'] == 0]['TGT_QTY']
                
                # Limit to the most recent observations for relevance
                non_deficit_data = non_deficit_data.tail(DR_PARAMETERS['DR_OBS_NUM'])
                
                if len(non_deficit_data) > 0:
                    group.loc[date, 'MEAN'] = non_deficit_data.mean()
                    group.loc[date, 'STD'] = non_deficit_data.std() if len(non_deficit_data) > 1 else 0
                    group.loc[date, 'COUNT_NONDEFICIT_DAYS'] = len(non_deficit_data)
        
        results.append(group.reset_index())
    
    T42 = pd.concat(results, ignore_index=True)
    
    # Forward-fill missing statistics - use the last known baseline if we don't have enough data
    T42 = T42.sort_values(['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID', 'PROMO_GROUP', 'PERIOD_DT'])
    T42['MEAN'] = T42.groupby(keys + ['PROMO_GROUP'])['MEAN'].fillna(method='ffill')
    T42['STD'] = T42.groupby(keys + ['PROMO_GROUP'])['STD'].fillna(method='ffill')
    T42['COUNT_NONDEFICIT_DAYS'] = T42.groupby(keys + ['PROMO_GROUP'])['COUNT_NONDEFICIT_DAYS'].fillna(method='ffill')
    
    # If we still don't have values (brand new product), use safe defaults
    T42['MEAN'] = T42['MEAN'].fillna(0)
    T42['STD'] = T42['STD'].fillna(1)
    T42['COUNT_NONDEFICIT_DAYS'] = T42['COUNT_NONDEFICIT_DAYS'].fillna(0)
    
    # Calculate the threshold for detecting unusually low sales (2 std devs below mean)
    T42['Threshold'] = T42['MEAN'] - 2 * T42['STD']
    
    # Now flag secondary deficits (more subtle stock-outs that we might have missed)
    T42['DEFICIT_FLG2'] = 0
    
    # Only update the dates we're processing in this run
    update_mask = T42['PERIOD_DT'] >= start_date
    
    # Rule 1: If we already flagged a primary deficit, it's definitely a secondary deficit too
    T42.loc[update_mask & (T42['DEFICIT_FLG1'] == 1), 'DEFICIT_FLG2'] = 1
    
    # Rule 2: Sales way below normal (statistical outlier)
    T42.loc[update_mask & (T42['TGT_QTY'] < T42['Threshold']), 'DEFICIT_FLG2'] = 1
    
    # Rule 3: For high-volume products, even a 10% drop is suspicious
    T42.loc[update_mask & (T42['MEAN'] >= HIGH_TURNOVER_TRSHD) & (T42['TGT_QTY'] < T42['MEAN'] * 0.1), 'DEFICIT_FLG2'] = 1
    
    # Clean up temporary grouping column
    T42 = T42.drop('PROMO_GROUP', axis=1)
    
    return T42


def demand_restoration_on_stock_def(T42 : pd.DataFrame, DR_PARAMETERS : dict, IB_HIST_START_DT : datetime.datetime,
                                     IB_HIST_END_DT : datetime.datetime, IB_UPDATE_HISTORY_DEPTH : int) -> pd.DataFrame:
    """
    Step 3.4.3
    Function restoring demand basing on stock deficit
    
    Parameters
    ----------
    T42 : pd.DataFrame
        T42 table received in the previous step
    DR_PARAMETERS : dict
        Configuration parameters used within the step
    IB_HIST_START_DT : datetime.datetime
        Minimal date that should be present in Demand Restored
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
    IB_UPDATE_HISTORY_DEPTH : int
        Number of days of historical information that should be considered within this step running
    
    Returns
    -------
    pd.DataFrame
        T43 table
    """
    T43 = T42.copy()
    
    # Figure out which dates need restoration
    if IB_UPDATE_HISTORY_DEPTH <= 0:
        start_date = IB_HIST_START_DT
    else:
        start_date = IB_HIST_END_DT - datetime.timedelta(days=IB_UPDATE_HISTORY_DEPTH)
    
    # Start with actual sales as the baseline
    T43['TGT_QTY_R'] = T43['TGT_QTY']
    
    # For deficit days where we have enough historical data, replace with the mean
    # This gives us the "true" demand that would have occurred without stock-outs
    update_mask = (T43['PERIOD_DT'] >= start_date) & (T43['DEFICIT_FLG2'] == 1) & (T43['COUNT_NONDEFICIT_DAYS'] >= DR_PARAMETERS['MIN_ND_DAYS'])
    T43.loc[update_mask, 'TGT_QTY_R'] = T43.loc[update_mask, 'MEAN']
    
    return T43


def update_restored_demand(T43 : pd.DataFrame, RESTORED_DEMAND : pd.DataFrame, 
                            IB_HIST_START_DT : datetime.datetime, IB_HIST_END_DT : datetime.datetime,
                            IB_UPDATE_HISTORY_DEPTH : int) -> pd.DataFrame:
    """
    Step 3.4.4
    Function updating the RESTORED_DEMAND table with new values
    
    Parameters
    ----------
    T43 : pd.DataFrame
        T43 table received in the previous step (or T3 depending on scenario)
    RESTORED_DEMAND : pd.DataFrame
        Previous version of RESTORED_DEMAND table
    IB_HIST_START_DT : datetime.datetime
        Minimal date that should be present in Demand Restored
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
    IB_UPDATE_HISTORY_DEPTH : int
        Number of days of historical information that should be considered within this step running
    
    Returns
    -------
    pd.DataFrame
        Updated RESTORED_DEMAND table
    """
    if RESTORED_DEMAND is None or RESTORED_DEMAND.empty:
        # First time running, no previous data to merge with
        return T43
    
    # For incremental updates, we merge old and new data
    if IB_UPDATE_HISTORY_DEPTH > 0:
        cutoff_date = IB_HIST_END_DT - datetime.timedelta(days=IB_UPDATE_HISTORY_DEPTH)
        
        # Keep historical data that we're not recalculating
        old_data = RESTORED_DEMAND[RESTORED_DEMAND['PERIOD_DT'] < cutoff_date]
        
        # Add in the newly calculated/updated data
        new_data = T43[T43['PERIOD_DT'] >= cutoff_date]
        
        # Combine them
        result = pd.concat([old_data, new_data], ignore_index=True)
    else:
        # Full refresh mode - replace everything
        result = T43
    
    return result


def history_extending(RESTORED_DEMAND : pd.DataFrame, FORECAST_FLAG : pd.DataFrame, PRODUCT_ATTR : pd.DataFrame, 
                     SEASONAL_FLAG_CONFIG : pd.DataFrame, DR_PARAMETERS : dict, 
                     IB_HIST_END_DT : datetime.datetime) -> pd.DataFrame:
    """
    Step 3.4.5
    Function extending demand series for short and seasonal time series
    
    Parameters
    ----------
    RESTORED_DEMAND : pd.DataFrame
        RESTORED_DEMAND table from previous step
    FORECAST_FLAG : pd.DataFrame
        FORECAST_FLAG table
    PRODUCT_ATTR : pd.DataFrame
        PRODUCT_ATTR table
    SEASONAL_FLAG_CONFIG : pd.DataFrame
        SEASONAL_FLAG_CONFIG table
    DR_PARAMETERS : dict
        Configuration parameters used within the step
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
        
    Returns
    -------
    pd.DataFrame
        Extended restored demand table
    
    """
    # Can't extend history without config data
    if SEASONAL_FLAG_CONFIG is None or SEASONAL_FLAG_CONFIG.empty:
        return RESTORED_DEMAND
    
    if PRODUCT_ATTR is None or PRODUCT_ATTR.empty:
        return RESTORED_DEMAND
    
    # Find which products are marked as seasonal (like holiday items, seasonal apparel, etc.)
    seasonal_products = pd.merge(
        PRODUCT_ATTR, 
        SEASONAL_FLAG_CONFIG[SEASONAL_FLAG_CONFIG['PRODUCT_ATTR_VALUE'] == 1],
        on=['PRODUCT_ATTR_NAME', 'PRODUCT_ATTR_VALUE'],
        how='inner'
    )['PRODUCT_ID'].unique().tolist()
    
    if len(seasonal_products) == 0:
        return RESTORED_DEMAND
    
    # Figure out how much history we have for each seasonal product
    keys = ['PRODUCT_ID', 'LOCATION_ID', 'CUSTOMER_ID', 'DISTR_CHANNEL_ID']
    
    # Focus on just the seasonal products
    forecast_seasonal = FORECAST_FLAG[FORECAST_FLAG['PRODUCT_ID'].isin(seasonal_products)].copy()
    
    if forecast_seasonal.empty:
        return RESTORED_DEMAND
    
    # Adjust end dates to not exceed what we actually know
    forecast_seasonal['PERIOD_END_DT_ADJ'] = forecast_seasonal['PERIOD_END_DT']
    forecast_seasonal.loc[forecast_seasonal['PERIOD_END_DT_ADJ'] > IB_HIST_END_DT, 'PERIOD_END_DT_ADJ'] = IB_HIST_END_DT
    
    # Convert to monthly periods for history depth calculation
    forecast_seasonal['MIN_MONTH'] = pd.to_datetime(forecast_seasonal['PERIOD_START_DT']).dt.to_period('M')
    forecast_seasonal['MAX_MONTH'] = pd.to_datetime(forecast_seasonal['PERIOD_END_DT_ADJ']).dt.to_period('M')
    
    # Calculate how many months of data we have for each product
    history_depth_df = forecast_seasonal.groupby(keys).agg({
        'MIN_MONTH': 'min',
        'MAX_MONTH': 'max'
    }).reset_index()
    
    history_depth_df['HISTORY_DEPTH'] = (history_depth_df['MAX_MONTH'] - history_depth_df['MIN_MONTH']).apply(lambda x: x.n)
    history_depth_df['MIN_MONTH_DT'] = history_depth_df['MIN_MONTH'].dt.to_timestamp()
    history_depth_df['MAX_MONTH_DT'] = history_depth_df['MAX_MONTH'].dt.to_timestamp()
    
    # Only extend history for products with the right amount of history
    # Too little = not reliable, too much = don't need it
    today = pd.Timestamp.today()
    months_since_max = (today.to_period('M') - history_depth_df['MAX_MONTH']).apply(lambda x: x.n)
    
    prolongation_mask = (
        (history_depth_df['HISTORY_DEPTH'] >= DR_PARAMETERS['MIN_PROLONG_HIST_MONTH']) &
        (history_depth_df['HISTORY_DEPTH'] <= DR_PARAMETERS['MAX_PROLONG_HIST_MONTH']) &
        (months_since_max < 12)
    )
    
    quadruples_to_extend = history_depth_df[prolongation_mask]
    
    if quadruples_to_extend.empty:
        return RESTORED_DEMAND
    
    # Get just the seasonal products we're extending
    RESTORED_DEMAND_seasonal = pd.merge(
        RESTORED_DEMAND,
        quadruples_to_extend[keys],
        on=keys,
        how='inner'
    )
    
    # Calculate typical demand for each product (used for filling gaps)
    medians = RESTORED_DEMAND_seasonal.groupby(keys)['TGT_QTY_R'].median().reset_index()
    medians = medians.rename(columns={'TGT_QTY_R': 'MEDIAN_TGT_QTY_R'})
    
    extended_data = []
    
    # For each seasonal product, create extended history
    for _, row in quadruples_to_extend.iterrows():
        quadruple_key = {k: row[k] for k in keys}
        min_month_dt = row['MIN_MONTH_DT']
        max_month_dt = row['MAX_MONTH_DT']
        
        # Get the actual history we have for this product
        existing_data = RESTORED_DEMAND_seasonal[
            (RESTORED_DEMAND_seasonal['PRODUCT_ID'] == quadruple_key['PRODUCT_ID']) &
            (RESTORED_DEMAND_seasonal['LOCATION_ID'] == quadruple_key['LOCATION_ID']) &
            (RESTORED_DEMAND_seasonal['CUSTOMER_ID'] == quadruple_key['CUSTOMER_ID']) &
            (RESTORED_DEMAND_seasonal['DISTR_CHANNEL_ID'] == quadruple_key['DISTR_CHANNEL_ID'])
        ].copy()
        
        # Get typical demand level for filling gaps
        median_val = medians[
            (medians['PRODUCT_ID'] == quadruple_key['PRODUCT_ID']) &
            (medians['LOCATION_ID'] == quadruple_key['LOCATION_ID']) &
            (medians['CUSTOMER_ID'] == quadruple_key['CUSTOMER_ID']) &
            (medians['DISTR_CHANNEL_ID'] == quadruple_key['DISTR_CHANNEL_ID'])
        ]['MEDIAN_TGT_QTY_R'].values[0]
        
        # Build a 2-year calendar for this product
        calendar_start = today - pd.DateOffset(years=2)
        calendar_dates = pd.date_range(calendar_start, today, freq='D')
        
        # Create the extended history by mapping last year's pattern to the year before
        # This helps seasonal products get a fuller picture of their yearly cycle
        extended_calendar = pd.DataFrame({'PERIOD_DT': calendar_dates})
        
        for col in keys:
            extended_calendar[col] = quadruple_key[col]
        
        # Start by filling everything with the median (baseline assumption)
        extended_calendar['TGT_QTY_R'] = median_val
        
        # Copy last year's pattern to the year before (seasonal replication)
        for _, hist_row in existing_data.iterrows():
            hist_date = pd.to_datetime(hist_row['PERIOD_DT'])
            prior_date = hist_date - pd.DateOffset(months=12)
            
            if prior_date in extended_calendar['PERIOD_DT'].values:
                extended_calendar.loc[extended_calendar['PERIOD_DT'] == prior_date, 'TGT_QTY_R'] = hist_row['TGT_QTY_R']
        
        # Copy over any other fields from the original data
        for col in existing_data.columns:
            if col not in extended_calendar.columns and col != 'PERIOD_DT' and col != 'TGT_QTY_R':
                extended_calendar[col] = existing_data[col].iloc[0]
        
        extended_data.append(extended_calendar)
    
    # Merge the extended seasonal data with regular products
    if len(extended_data) > 0:
        extended_df = pd.concat(extended_data, ignore_index=True)
        
        # Keep all the non-seasonal products as they were
        non_extended_data = RESTORED_DEMAND[~RESTORED_DEMAND['PRODUCT_ID'].isin(seasonal_products)]
        
        # Put it all together
        result = pd.concat([non_extended_data, extended_df], ignore_index=True)
    else:
        result = RESTORED_DEMAND
    
    return result


def demand_restoration_algorithm(DR_PARAMETERS : dict, TGT_VAR_CONFIG : dict,
                  IB_MAX_DT : datetime.datetime, IB_UPDATE_HISTORY_DEPTH : int,
                 IB_HIST_START_DT : datetime.datetime, IB_HIST_END_DT : datetime.datetime,
                 hierarchies : dict, STOCK : pd.DataFrame, PROMO : pd.DataFrame, 
                SALES : pd.DataFrame, FORECAST_FLAG : pd.DataFrame,
                RESTORED_DEMAND : pd.DataFrame, HIGH_TURNOVER_TRSHD : float,
                PRODUCT_ATTR : pd.DataFrame, SEASONAL_FLAG_CONFIG : pd.DataFrame) -> pd.DataFrame:
    """
    This step defines how sales history should be treated as a demand.
    Particularly, the main purpose of this transformation is to provide downstream steps
        with as most as possible correct information regarding unconstrained demand observed in the past.
        
    Parameters
    ----------
    DR_PARAMETERS : dict
        Configuration parameters used within the step
    TGT_VAR_CONFIG : dict
        Configuration parameters used within the step
    IB_MAX_DT
        Maximal date which is used for data preparation (e.g. 01/01/2100)
    IB_UPDATE_HISTORY_DEPTH : int
        Number of days of historical information that should be considered within this step running,
        i.e. only dates since (>=) IB_HIST_END_DT -  IB_UPDATE_HISTORY_DEPTH should be used within step
    IB_HIST_START_DT : datetime.datetime
        Minimal date that should be present in Demand Restored
    IB_HIST_END_DT : datetime.datetime
        Last known date (i.e. sales and stock information is known)
    hierarchies : dict
        Dictionary containg matches of key names with the relevant hierarchical tables
    STOCK : pd.DataFrame
        STOCK table
    PROMO : pd.DataFrame
        PROMO table
    SALES : pd.DataFrame
        SALES table
    FORECAST_FLAG : pd.DataFrame
        FORECAST_FLAG table
    RESTORED_DEMAND
        RESTORED_DEMAND table
    HIGH_TURNOVER_TRSHD
        Parameter
    PRODUCT_ATTR : pd.DataFrame
        PRODUCT_ATTR table
    SEASONAL_FLAG_CONFIG : pd.DataFrame
        SEASONAL_FLAG_CONFIG table
        
    Returns
    -------
    pd.DataFrame
        Table containing restored demand
    """
    # Figure out which restoration approach to use based on config
    dr_scen = TGT_VAR_CONFIG.get('dr_scen', 0)
    link_with_stock = TGT_VAR_CONFIG.get('link_with_stock', 0)
    
    # Can't restore demand if there's no sales data to work with
    if SALES is None or SALES.empty:
        dr_scen = 0
    
    # Step 3.1 - Prepare sales and demand data
    T1 = prepare_sales_and_demand(FORECAST_FLAG, DR_PARAMETERS, IB_HIST_START_DT, IB_HIST_END_DT, IB_UPDATE_HISTORY_DEPTH, SALES)
    
    # Steps 3.2 and 3.3 - Add stock data and promo flag
    T3 = add_stock_data_and_promo_flag(T1, STOCK, PROMO, TGT_VAR_CONFIG)
    
    # Decide which restoration methods to apply
    execute_scenario_1 = False
    execute_scenario_2 = False
    
    if dr_scen == 1:
        # Scenario 1: Stock-based restoration (for retail/stores with inventory data)
        if not STOCK.empty and link_with_stock != 0:
            execute_scenario_1 = True
        else:
            dr_scen = 0
    elif dr_scen == 2:
        # Scenario 2: Seasonal extension only (for products with yearly patterns)
        if PRODUCT_ATTR is not None and not PRODUCT_ATTR.empty and SEASONAL_FLAG_CONFIG is not None and not SEASONAL_FLAG_CONFIG.empty:
            execute_scenario_2 = True
        else:
            dr_scen = 0
    elif dr_scen == 3:
        # Scenario 3: Full treatment (both stock-based and seasonal)
        if not STOCK.empty and link_with_stock != 0:
            execute_scenario_1 = True
        if PRODUCT_ATTR is not None and not PRODUCT_ATTR.empty and SEASONAL_FLAG_CONFIG is not None and not SEASONAL_FLAG_CONFIG.empty:
            execute_scenario_2 = True
        if not execute_scenario_1 and not execute_scenario_2:
            dr_scen = 0
    
    # Run the stock-based restoration if needed
    if execute_scenario_1:
        # Identify obvious stock-outs (empty shelves)
        T41 = primiry_deficit_flg_def(T3, DR_PARAMETERS)
        
        # Find subtle stock-outs (low inventory situations)
        T42 = secondary_deficit_flg_def(T41, IB_HIST_START_DT, IB_HIST_END_DT, IB_UPDATE_HISTORY_DEPTH, HIGH_TURNOVER_TRSHD, DR_PARAMETERS)
        
        # Replace deficit-day sales with what we think true demand was
        T43 = demand_restoration_on_stock_def(T42, DR_PARAMETERS, IB_HIST_START_DT, IB_HIST_END_DT, IB_UPDATE_HISTORY_DEPTH)
    else:
        T43 = T3
    
    # Merge with any existing restored demand data
    updated_demand = update_restored_demand(T43, RESTORED_DEMAND, IB_HIST_START_DT, IB_HIST_END_DT, IB_UPDATE_HISTORY_DEPTH)
    
    # Run the seasonal extension if needed
    if execute_scenario_2:
        # Extend history for seasonal products using last year's pattern
        result = history_extending(updated_demand, FORECAST_FLAG, PRODUCT_ATTR, SEASONAL_FLAG_CONFIG, DR_PARAMETERS, IB_HIST_END_DT)
    else:
        result = updated_demand
    
    # Make sure dates are properly formatted
    result['PERIOD_DT'] = pd.to_datetime(result['PERIOD_DT'])
    
    return result