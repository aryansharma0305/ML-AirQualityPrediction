"""Publish the frozen 70 predictors without refitting or changing row order."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
stage = ROOT / '2_FeatureEngineering'
manifest = json.loads((stage / 'results/selection_manifest.json').read_text())
features = manifest['selected_features']
source = pd.read_parquet(stage / 'data/provisional_70_feature_matrix.parquet')
assert len(features) == len(set(features)) == 70
matrix = source[features]
assert not matrix.isna().any().any()
output = ROOT / '_70Features_final.parquet'
matrix.to_parquet(output, index=False)
metadata = source.drop(columns=features)
metadata.to_parquet(stage / 'data/final_dataset_metadata.parquet', index=False)
assert pd.read_parquet(output).equals(matrix.reset_index(drop=True))
record = {'rows': len(matrix), 'predictors': len(features), 'features': features,
          'metadata_columns': metadata.columns.tolist(),
          'metadata_path': '2_FeatureEngineering/data/final_dataset_metadata.parquet',
          'alignment': 'Same positional row order; join before filtering or sorting.',
          'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
          'warning': manifest['warning']}
(stage / 'results/final_dataset_manifest.json').write_text(json.dumps(record, indent=2))
print(f'Exported {len(matrix):,} rows and {len(features)} predictors to {output.name}')
