"""Replay the archived prediction from raw trajectories and compare numeric outputs."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'scripts'/'l64'))
import lattice_leave_lmax_prediction as test
test.ROOT = root
raw = tuple(root/'data/lattice_raw'/name for name in
            ('lattice_gas_phase_switch_trajectories.npz','lattice_gas_additional_replicas.npz'))
expected = ['893b24a196884b63a2a9322a8abefa2790e2d0dbd5121d9a09e75943e59968bc',
            '8f86900706381c7064f9ffe6164f8166df4154662234a29ea42024e967aef679']
assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in raw] == expected
co, curves, diag, meta, _ = test.analyze(raw, 40, 2000, 26080611)
for name, result in [('coefficients',co),('curves',curves),('diagnostics',diag)]:
    archived = pd.read_csv(root/'data/l64'/('lattice_leave_lmax_prediction_'+name+'.csv'))
    assert result.shape == archived.shape and list(result.columns)==list(archived.columns)
    for key in result:
        if pd.api.types.is_numeric_dtype(result[key]):
            np.testing.assert_allclose(result[key],archived[key],rtol=2e-4,atol=1e-9, equal_nan=True,err_msg=key)
        else:
            assert list(result[key].astype(str)) == list(archived[key].astype(str)), key
print(diag.loc[(diag.analysis_config=='primary') & (diag.covariance_relative_eigenvalue_threshold==1e-8),
               ['target','maximum_relative_difference_to_heldout_peak','covariance_centered_bootstrap_p_value']].to_string(index=False))
