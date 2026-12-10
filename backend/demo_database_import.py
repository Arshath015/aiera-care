from sqlalchemy import Integer, MetaData, create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine


def merge_sqlite_database(source_path: str, target_engine: Engine, target_metadata: MetaData) -> dict[str, int]:
    if target_engine.dialect.name not in ("postgresql", "sqlite"):
        raise ValueError("The target database must be PostgreSQL or SQLite.")

    source_engine = create_engine("sqlite:///" + source_path.replace("\\", "/"))
    source_metadata = MetaData()
    source_metadata.reflect(bind=source_engine)
    if "patients" not in source_metadata.tables:
        source_engine.dispose()
        raise ValueError("The uploaded database does not contain a patients table.")

    insert_for_dialect = postgresql_insert if target_engine.dialect.name == "postgresql" else sqlite_insert
    imported_rows: dict[str, int] = {}
    try:
        with source_engine.connect() as source, target_engine.begin() as target:
            for table in target_metadata.sorted_tables:
                source_table = source_metadata.tables.get(table.name)
                if source_table is None:
                    continue

                source_columns = {column.name for column in source_table.columns}
                target_columns = [column.name for column in table.columns if column.name in source_columns]
                imported_rows[table.name] = 0
                for row in source.execute(select(source_table)).mappings():
                    values = {name: row[name] for name in target_columns}
                    result = target.execute(
                        insert_for_dialect(table).values(**values).on_conflict_do_nothing()
                    )
                    imported_rows[table.name] += max(result.rowcount or 0, 0)

            if target_engine.dialect.name == "postgresql":
                preparer = target_engine.dialect.identifier_preparer
                for table in target_metadata.sorted_tables:
                    for column in table.primary_key.columns:
                        if not isinstance(column.type, Integer):
                            continue
                        sequence_name = target.scalar(
                            text("SELECT pg_get_serial_sequence(:table_name, :column_name)"),
                            {"table_name": table.name, "column_name": column.name},
                        )
                        if not sequence_name:
                            continue
                        table_name = preparer.quote(table.name)
                        column_name = preparer.quote(column.name)
                        max_value = target.scalar(text(f"SELECT MAX({column_name}) FROM {table_name}"))
                        if max_value is not None:
                            target.execute(
                                text("SELECT setval(CAST(:sequence_name AS regclass), :max_value, true)"),
                                {"sequence_name": sequence_name, "max_value": max_value},
                            )
    finally:
        source_engine.dispose()

    return imported_rows


def database_row_counts(target_engine: Engine, target_metadata: MetaData) -> dict[str, int]:
    with target_engine.connect() as connection:
        return {
            table.name: connection.scalar(select(func.count()).select_from(table))
            for table in target_metadata.sorted_tables
        }
