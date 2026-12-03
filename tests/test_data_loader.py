import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataFormatError, load_file, mean_motion_to_altitude, parse_tle_text

# Real-format ISS TLE (structure per the CelesTrak/Space-Track TLE spec).
ISS_TLE = (
    "ISS (ZARYA)\n"
    "1 25544U 98067A   24001.50000000  .00016717  00000+0  30000-3 0  9993\n"
    "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.50000000431234\n"
)


def test_mean_motion_to_altitude_iss():
    # 15.5 rev/day corresponds to ~420 km for a near-circular orbit.
    alt = mean_motion_to_altitude([15.5], [0.0])
    assert 410 < alt["altitude_km"].iloc[0] < 430
    assert np.isclose(alt["perigee_km"].iloc[0], alt["apogee_km"].iloc[0])


def test_parse_tle_text():
    df = parse_tle_text(ISS_TLE)
    assert len(df) == 1
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 12:00", tz="UTC")
    assert df["mean_motion"].iloc[0] == 15.5
    assert df["eccentricity"].iloc[0] == pytest.approx(0.0006703)


def test_load_altitude_csv_with_aliases():
    csv = b"Date,ALTITUDE\n2024-01-01,420.1\n2024-01-02,420.0\n"
    df, kind = load_file("a.csv", csv)
    assert list(df.columns) == ["timestamp", "altitude_km"]
    assert kind == "Altitude CSV"
    assert df["altitude_km"].tolist() == [420.1, 420.0]


def test_load_space_track_csv():
    csv = b"OBJECT_NAME,EPOCH,MEAN_MOTION,ECCENTRICITY\nISS,2024-01-01T12:00:00,15.5,0.0005\n"
    df, kind = load_file("gp_history.csv", csv)
    assert "TLE/OMM" in kind
    assert 410 < df["altitude_km"].iloc[0] < 430


def test_load_xyz_csv():
    csv = b"timestamp,x_km,y_km,z_km\n2024-01-01T00:00:00Z,6791,0,0\n"
    df, _ = load_file("pos.csv", csv)
    assert df["altitude_km"].iloc[0] == pytest.approx(420.0)


def test_missing_columns_raise_clear_error():
    with pytest.raises(DataFormatError, match="time column"):
        load_file("bad.csv", b"foo,bar\n1,2\n")
    with pytest.raises(DataFormatError, match="altitude"):
        load_file("bad.csv", b"date,bar\n2024-01-01,2\n")
