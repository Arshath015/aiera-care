import tempfile
import unittest
from pathlib import Path

from sqlalchemy import Column, ForeignKey, Integer, MetaData, String, Table, create_engine, insert, select

from demo_database_import import database_row_counts, merge_sqlite_database


class DemoDatabaseImportTests(unittest.TestCase):
    def test_import_adds_missing_rows_without_overwriting_existing_rows(self):
        source_metadata = MetaData()
        source_users = Table(
            "users",
            source_metadata,
            Column("id", Integer, primary_key=True),
            Column("username", String, unique=True),
        )
        source_patients = Table(
            "patients",
            source_metadata,
            Column("id", String, primary_key=True),
            Column("user_id", Integer, ForeignKey("users.id")),
            Column("name", String),
        )

        target_metadata = MetaData()
        target_users = Table(
            "users",
            target_metadata,
            Column("id", Integer, primary_key=True),
            Column("username", String, unique=True),
        )
        target_patients = Table(
            "patients",
            target_metadata,
            Column("id", String, primary_key=True),
            Column("user_id", Integer, ForeignKey("users.id")),
            Column("name", String),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.sqlite"
            source_engine = create_engine("sqlite:///" + str(source_path).replace("\\", "/"))
            target_engine = create_engine("sqlite:///" + str(Path(temp_dir) / "target.sqlite").replace("\\", "/"))
            source_metadata.create_all(source_engine)
            target_metadata.create_all(target_engine)
            with source_engine.begin() as source:
                source.execute(insert(source_users), [{"id": 1, "username": "doctor"}])
                source.execute(insert(source_patients), [{"id": "DEMO-1", "user_id": 1, "name": "Demo Patient"}])
            with target_engine.begin() as target:
                target.execute(insert(target_users), [{"id": 1, "username": "doctor"}])

            imported = merge_sqlite_database(str(source_path), target_engine, target_metadata)

            with target_engine.connect() as target:
                patients = target.execute(select(target_patients)).mappings().all()
            counts = database_row_counts(target_engine, target_metadata)
            self.assertEqual(imported["users"], 0)
            self.assertEqual(imported["patients"], 1)
            self.assertEqual(counts, {"users": 1, "patients": 1})
            self.assertEqual([patient["id"] for patient in patients], ["DEMO-1"])
            source_engine.dispose()
            target_engine.dispose()


if __name__ == "__main__":
    unittest.main()
