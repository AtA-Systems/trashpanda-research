from scripts import d13_tables, verify_d13


def test_terminal_report():
    folder = verify_d13.REPORT
    assert verify_d13.run.parent.digest(folder/'complete.json') == (
        '8c075dcb1b93b442550575a162d207e27ff269564545fc1400afb568e56143d8')
    result = verify_d13.verify(verify_d13.corpus.generate())
    assert result['advance']
    for name, text in d13_tables.tables():
        assert (folder/name).read_text() == text
