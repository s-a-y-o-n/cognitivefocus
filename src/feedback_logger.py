# src/feedback_logger.py

import pandas as pd
import os
from datetime import datetime

def log_outcome(username, project_root, intervention, outcome):
    """Logs the outcome (SUCCESS/FAILURE) of an intervention."""
    DATA_FOLDER = os.path.join(project_root, 'data')
    feedback_file = os.path.join(DATA_FOLDER, f"feedback_{username}.csv")
    
    new_log = pd.DataFrame([{
        'timestamp': datetime.now().isoformat(),
        'intervention': intervention,
        'outcome': outcome
    }])
    
    if not os.path.exists(feedback_file):
        new_log.to_csv(feedback_file, index=False, header=True)
    else:
        new_log.to_csv(feedback_file, index=False, header=False, mode='a')
    
    print(f"Logged intervention outcome: {intervention}, {outcome}")