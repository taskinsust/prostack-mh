"""Self-authored, non-personal artificial fixtures. No real Reddit content."""
import csv
import hashlib
import io

from .data import FixtureCSV, SCHEMA, SPLITS


def fixture_csv(split, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(SCHEMA)
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8")
    return FixtureCSV(split, payload, hashlib.sha256(payload).hexdigest())


def sample_fixtures():
    """Unrelated fantasy objects; labels are arbitrary interface-test integers."""
    fixtures = []
    for split in SPLITS:
        rows = []
        for source_name, source_id, count in (("anxiety", "1", 8 if split == "train" else 2),
                                              ("depression", "3", 9 if split == "train" else 2)):
            for i in range(count):
                marker = f"{split}{source_id}{i}"
                rows.append((f"synthetic-{marker}", f"Toy {marker}",
                             " ".join(f"fantasy{marker}{word}" for word in ("lantern", "violet", "copper", "parcel", "orbit", "puzzle", "harbor")),
                             source_name, source_id))
        fixtures.append(fixture_csv(split, rows))
    return tuple(fixtures)
