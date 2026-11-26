"""Pairing, subject/night parsing, duplicate + cross-check detection."""

import pytest


class DummyCfg:
    base_url = "https://physionet.org/files/sleep-edfx/1.0.0/"
    subset = "sleep-cassette"
    dataset_version = "1.0.0"


def test_parse_ids_from_naming_convention(nb):
    assert nb["recording_id"]("SC4001E0-PSG.edf") == "SC4001"
    assert nb["recording_id"]("SC4001EC-Hypnogram.edf") == "SC4001"
    assert nb["recording_id"]("SC4822G0-PSG.edf") == "SC4822"
    assert nb["recording_id"]("SC4261FM-Hypnogram.edf") == "SC4261"
    assert nb["parse_ids"]("SC4001") == {"subject_id": 0, "night": 1}
    assert nb["parse_ids"]("SC4822") == {"subject_id": 82, "night": 2}
    assert nb["recording_id"]("SC4001E0-PSG.EDF") is None  # strict case
    assert nb["recording_id"]("ST7171J0-PSG.edf") is None  # telemetry
    assert nb["recording_id"]("not_a_file.edf") is None


def test_pairing_by_identity_not_position(nb, tmp_path):
    listing = ["SC4002E0-PSG.edf", "SC4001EC-Hypnogram.edf",
               "SC4001E0-PSG.edf", "SC4002EC-Hypnogram.edf"]
    sha = {f"sleep-cassette/{f}": "ab" for f in listing}
    inv = nb["build_inventory"](DummyCfg, tmp_path,
                                listing=listing, sha_map=sha)
    assert inv["discovered"]["recordings"] == 2
    for rid in ("SC4001", "SC4002"):
        r = inv["recordings"][rid]
        assert r["pairing_status"] == "paired"
        assert r["subject_id"] == 0
        assert r["night"] == int(rid[-1])


def test_missing_partner_and_unparsable_flagged(nb, tmp_path):
    listing = ["SC4001E0-PSG.edf", "SC4003E0-PSG.edf", "mystery.edf"]
    sha = {f"sleep-cassette/{f}": "ab" for f in listing}
    inv = nb["build_inventory"](DummyCfg, tmp_path,
                                listing=listing, sha_map=sha)
    assert inv["recordings"]["SC4001"]["pairing_status"] == "missing_partner"
    assert inv["recordings"]["SC4003"]["pairing_status"] == "missing_partner"
    assert any("mystery.edf" in i for i in inv["issues"])
    assert inv["discrepancy"]  # counts reported, not forced


def test_missing_sha_flagged(nb, tmp_path):
    listing = ["SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf"]
    inv = nb["build_inventory"](DummyCfg, tmp_path,
                                listing=listing, sha_map={})
    r = inv["recordings"]["SC4001"]
    assert r["pairing_status"] == "paired"
    assert "missing official sha256" in r["issues"]
