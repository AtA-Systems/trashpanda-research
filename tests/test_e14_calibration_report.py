import gzip
import json

import pytest

from scripts.e14_calibration_report import report, ROOT


def test_calibration_and_feasibility():
    with gzip.open(ROOT / 'ledger.json.gz') as f:
        ledger = json.load(f)
    result = report(ledger)
    assert result == json.loads((ROOT / 'calibration.json').read_bytes())
    assert result['elapsed_seconds'] + result['remaining_at_release_seconds'] == 86400
    assert not any(row['time_fits'] for row in result['forecasts'])
    assert len(result['candidate_only']['replacement']) == 20
    assert len(result['candidate_only']['main']) == 60
    ledger['jobs'].pop()
    with pytest.raises(ValueError):
        report(ledger)
