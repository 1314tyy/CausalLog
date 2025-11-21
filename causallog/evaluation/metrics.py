"""
Evaluation metrics calculation for CausalLog.
"""

import pandas as pd
from tqdm import tqdm


def calculate_grouping_accuracy(df_groundtruth, df_parsedlog, filter_templates=None):
    """
    Calculate Grouping Accuracy (GA) and F-measure Grouping Accuracy (FGA).
    
    GA measures the percentage of log messages correctly grouped.
    FGA is the F1 score for grouping accuracy.
    
    Args:
        df_groundtruth: DataFrame with ground truth templates
        df_parsedlog: DataFrame with parsed templates
        filter_templates: Optional list of templates to filter
        
    Returns:
        Tuple of (GA, FGA)
    """
    # Remove invalid groundtruth event IDs
    null_logids = df_groundtruth[~df_groundtruth['EventTemplate'].isnull()].index
    df_groundtruth = df_groundtruth.loc[null_logids]
    df_parsedlog = df_parsedlog.loc[null_logids]
    
    series_groundtruth = df_groundtruth['EventTemplate']
    series_parsedlog = df_parsedlog['EventTemplate']
    
    series_groundtruth_valuecounts = series_groundtruth.value_counts()
    series_parsedlog_valuecounts = series_parsedlog.value_counts()
    
    df_combined = pd.concat([series_groundtruth, series_parsedlog], axis=1, 
                           keys=['groundtruth', 'parsedlog'])
    grouped_df = df_combined.groupby('groundtruth')
    
    accurate_events = 0  # Number of correctly parsed log lines
    accurate_templates = 0  # Number of correctly parsed templates
    
    if filter_templates is not None:
        filter_identify_templates = set()
    
    for ground_truthId, group in tqdm(grouped_df, desc="Calculating GA"):
        series_parsedlog_logId_valuecounts = group['parsedlog'].value_counts()
        
        if filter_templates is not None and ground_truthId in filter_templates:
            for parsed_eventId in series_parsedlog_logId_valuecounts.index:
                filter_identify_templates.add(parsed_eventId)
        
        # Check if all log messages with this ground truth template
        # are grouped into a single parsed template
        if series_parsedlog_logId_valuecounts.size == 1:
            parsed_eventId = series_parsedlog_logId_valuecounts.index[0]
            # Check if all log messages with this parsed template
            # belong to the same ground truth template
            if len(group) == series_parsedlog[series_parsedlog == parsed_eventId].size:
                if (filter_templates is None) or (ground_truthId in filter_templates):
                    accurate_events += len(group)
                    accurate_templates += 1
    
    # Calculate GA and FGA
    if filter_templates is not None:
        GA = float(accurate_events) / len(series_groundtruth[series_groundtruth.isin(filter_templates)])
        PGA = float(accurate_templates) / len(filter_identify_templates) if len(filter_identify_templates) > 0 else 0.0
        RGA = float(accurate_templates) / len(filter_templates)
    else:
        GA = float(accurate_events) / len(series_groundtruth)
        PGA = float(accurate_templates) / len(series_parsedlog_valuecounts) if len(series_parsedlog_valuecounts) > 0 else 0.0
        RGA = float(accurate_templates) / len(series_groundtruth_valuecounts) if len(series_groundtruth_valuecounts) > 0 else 0.0
    
    # Calculate FGA (F-measure)
    FGA = 0.0
    if PGA != 0 or RGA != 0:
        FGA = 2 * (PGA * RGA) / (PGA + RGA)
    
    print('Grouping_Accuracy (GA): {:.4f}, FGA: {:.4f}'.format(GA, FGA))
    return GA, FGA


def calculate_parsing_accuracy(df_groundtruth, df_parsedlog, filter_templates=None):
    """
    Calculate Parsing Accuracy (PA).
    
    PA measures the percentage of log messages correctly parsed
    (i.e., parsed template exactly matches ground truth template).
    
    Args:
        df_groundtruth: DataFrame with ground truth templates
        df_parsedlog: DataFrame with parsed templates
        filter_templates: Optional list of templates to filter
        
    Returns:
        PA (float)
    """
    if filter_templates is not None:
        df_groundtruth = df_groundtruth[df_groundtruth['EventTemplate'].isin(filter_templates)]
        df_parsedlog = df_parsedlog.loc[df_groundtruth.index]
    
    # Count messages where parsed template exactly matches ground truth
    correctly_parsed_messages = df_parsedlog[['EventTemplate']].eq(
        df_groundtruth[['EventTemplate']]
    ).values.sum()
    
    total_messages = len(df_parsedlog[['Content']])
    
    PA = float(correctly_parsed_messages) / total_messages if total_messages > 0 else 0.0
    
    print('Parsing_Accuracy (PA): {:.4f}'.format(PA))
    return PA


def evaluate_template_level(df_groundtruth, df_parsedlog, filter_templates=None):
    """
    Calculate template-level accuracy metrics: FTA, PTA, RTA.
    
    - PTA (Precision Template-level Accuracy): Precision at template level
    - RTA (Recall Template-level Accuracy): Recall at template level
    - FTA (F-measure Template-level Accuracy): F1 score at template level
    
    Args:
        df_groundtruth: DataFrame with ground truth templates
        df_parsedlog: DataFrame with parsed templates
        filter_templates: Optional list of templates to filter
        
    Returns:
        Tuple of (tool_templates, ground_templates, FTA, PTA, RTA)
    """
    correct_parsing_templates = 0
    
    if filter_templates is not None:
        filter_identify_templates = set()
    
    # Remove invalid groundtruth event IDs
    null_logids = df_groundtruth[~df_groundtruth['EventTemplate'].isnull()].index
    df_groundtruth = df_groundtruth.loc[null_logids]
    df_parsedlog = df_parsedlog.loc[null_logids]
    
    series_groundtruth = df_groundtruth['EventTemplate']
    series_parsedlog = df_parsedlog['EventTemplate']
    series_groundtruth_valuecounts = series_groundtruth.value_counts()
    
    df_combined = pd.concat([series_groundtruth, series_parsedlog], axis=1,
                           keys=['groundtruth', 'parsedlog'])
    grouped_df = df_combined.groupby('parsedlog')
    
    for identified_template, group in tqdm(grouped_df, desc="Calculating template-level metrics"):
        # Get corresponding oracle templates for this identified template
        corr_oracle_templates = set(list(group['groundtruth']))
        
        if filter_templates is not None and len(corr_oracle_templates.intersection(set(filter_templates))) > 0:
            filter_identify_templates.add(identified_template)
        
        # Check if identified template exactly matches one ground truth template
        # and all log messages with this identified template belong to that ground truth
        if corr_oracle_templates == {identified_template}:
            if (filter_templates is None) or (identified_template in filter_templates):
                correct_parsing_templates += 1
    
    # Calculate PTA, RTA, FTA
    if filter_templates is not None:
        PTA = correct_parsing_templates / len(filter_identify_templates) if len(filter_identify_templates) > 0 else 0.0
        RTA = correct_parsing_templates / len(filter_templates) if len(filter_templates) > 0 else 0.0
    else:
        PTA = correct_parsing_templates / len(grouped_df) if len(grouped_df) > 0 else 0.0
        RTA = correct_parsing_templates / len(series_groundtruth_valuecounts) if len(series_groundtruth_valuecounts) > 0 else 0.0
    
    FTA = 0.0
    if PTA != 0 or RTA != 0:
        FTA = 2 * (PTA * RTA) / (PTA + RTA)
    
    tool_templates = len(grouped_df) if filter_templates is None else len(filter_identify_templates)
    ground_templates = len(series_groundtruth_valuecounts) if filter_templates is None else len(filter_templates)
    
    print('PTA: {:.4f}, RTA: {:.4f}, FTA: {:.4f}'.format(PTA, RTA, FTA))
    print("Identified templates: {}, Ground truth templates: {}".format(tool_templates, ground_templates))
    
    return tool_templates, ground_templates, FTA, PTA, RTA

