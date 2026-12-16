import importlib
from unittest import mock

import pytest
from sqlalchemy.orm import Session

from db_plugins.db.sql._connection_pipeline import PsqlDatabase
from db_plugins.db.sql.models_pipeline import Base


def test_session(psql_db: PsqlDatabase):
    with psql_db.session() as session:
        assert isinstance(session, Session)


@mock.patch("db_plugins.db.sql._connection_pipeline.Base")
def test_create_db(base: Base, psql_db: PsqlDatabase):
    psql_db.create_db()
    base.metadata.create_all.assert_called()


@pytest.mark.parametrize(
    "module",
    [
        "db_plugins.db.sql._connection_pipeline",
        "db_plugins.db.sql._connection_archive_probability",
    ],
)
@pytest.mark.parametrize(
    "schema, expected",
    [
        ("multisurvey,public", "multisurvey"),
        (" multisurvey , public", "multisurvey"),
        ("multisurvey", "multisurvey"),
        (None, None),
    ],
)
def test_create_db_partitions_use_first_schema_of_search_path(
    module: str, schema: str | None, expected: str | None, mock_engine
):
    database_class = importlib.import_module(module).PsqlDatabase
    config = {"USER": "u", "PASSWORD": "p", "HOST": "h", "PORT": "5432", "DB_NAME": "d"}
    if schema is not None:
        config["SCHEMA"] = schema
    database = database_class(config, engine=mock_engine)

    # A plain class, because Mock refuses to create dunder attributes.
    class Partitioned:
        __n_partitions__ = 2
        __create_partitions__ = mock.Mock()

    with mock.patch(f"{module}.Base") as base:
        base.registry.mappers = [mock.Mock(class_=Partitioned)]
        database.create_db()

    Partitioned.__create_partitions__.assert_called_once()
    assert Partitioned.__create_partitions__.call_args.args[1] == expected
    # The search path the steps connect with is unchanged.
    assert database.schema == schema


@mock.patch("db_plugins.db.sql._connection_pipeline.Base")
def test_drop_db(base: Base, psql_db: PsqlDatabase):
    psql_db.drop_db()
    base.metadata.drop_all.assert_called()
