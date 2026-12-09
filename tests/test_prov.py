from harness.prov import ContentStore, ProvenanceLog, ProvenanceRecord


def test_record_repro_key_stable_and_sensitive():
    a = ProvenanceRecord()
    a.code.tree_hash = "t"
    a.environment.env_hash = "e"
    a.params = {"rank": 10}
    b = a.model_copy(deep=True)
    assert a.repro_key() == b.repro_key()
    b.params = {"rank": 11}
    assert a.repro_key() != b.repro_key()


def test_record_finalize_signs():
    rec = ProvenanceRecord().finalize()
    assert rec.signature
    assert rec.prov["prov:Activity"] == rec.run_id


def test_log_appends_and_reads(tmp_path):
    log = ProvenanceLog(tmp_path)
    log.append(ProvenanceRecord())
    log.append(ProvenanceRecord())
    assert len(log.read_all()) == 2
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_store_roundtrip_and_verify(tmp_path):
    store = ContentStore(tmp_path)
    ref = store.put_bytes(b"hello")
    assert store.exists(ref) and store.verify(ref)
    assert store.get(ref).read_bytes() == b"hello"
    ref2 = store.put_bytes(b"tampered")
    assert ref2 != ref
