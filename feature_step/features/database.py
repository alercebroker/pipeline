from contextlib import contextmanager
from typing import Callable, ContextManager, List, Optional

import pandas as pd
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import NullPool
from psycopg2.extensions import quote_ident
from db_plugins.db.sql.models_pipeline import ZtfReference


def _set_search_path_on_connect(engine, schema):
    """Apply `schema` with a SET on every new connection.

    The `-csearch_path` startup option is dropped by PgBouncer
    (ignore_startup_parameters=options), which left sessions on the DB user's
    default search_path. A SET after connecting is passed through, and holds for
    the whole connection in PgBouncer's session mode.
    """
    schemas = [s.strip() for s in schema.split(",") if s.strip()]

    @event.listens_for(engine, "connect")
    def _set_search_path(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute(
            "SET search_path TO " + ", ".join(quote_ident(s, cursor) for s in schemas)
        )
        cursor.close()
        dbapi_connection.commit()  # a later rollback would otherwise undo the SET


class PSQLConnection:
    def __init__(self, config: dict, echo=False, poolclass: str | None = None) -> None:
        url = self.__format_db_url(config)

        if poolclass == "NullPool":
            poolclass = NullPool
        else:
            poolclass = None

        self._engine = create_engine(url, echo=echo, poolclass=poolclass)
        schema = config.get("SCHEMA")
        if schema:
            _set_search_path_on_connect(self._engine, schema)
        self._session_factory = sessionmaker(
            self._engine,
        )

    def __format_db_url(self, config):
        return f"postgresql://{config['USER']}:{config['PASSWORD']}@{config['HOST']}:{config['PORT']}/{config['DB_NAME']}"

    @contextmanager
    def session(self) -> Callable[..., ContextManager[Session]]:
        session: Session = self._session_factory()
        try:
            yield session
        except Exception as e:
            session.rollback()
            raise
        finally:
            session.close()


def parse_sql_reference(reference_models: list, keys) -> pd.DataFrame:
    reference_info = []
    for ref in reference_models:
        ref = ref[0].__dict__
        reference_info.append([ref[k] for k in keys])
    return pd.DataFrame(reference_info, columns=keys)


def get_sql_references(
    oids: List[str], db_sql: PSQLConnection, keys: List[str], schema: str = "public"
) -> Optional[pd.DataFrame]:
    if db_sql is None:
        return None
    with db_sql.session() as session:
        stmt = select(ZtfReference).where(ZtfReference.oid.in_(oids))
        reference = session.execute(
            stmt,
            execution_options={"schema_translate_map": {None: schema}}
        ).all()
        df = parse_sql_reference(reference, keys)
        return df


def get_feature_name_lut(db_sql: PSQLConnection, schema: str, sid: int, tid: int, logger=None) -> dict:
    """Fetch feature name lookup table from multisurvey schema for LSST survey."""
    if db_sql is None:
        if logger:
            logger.warning("No database connection available for feature name lookup")
        return {}
    
    try:
        from sqlalchemy import text
        
        with db_sql.session() as session:
            # Query the feature_name_lut table from configured schema filtering by sid and tid
            query = text(
                f"SELECT feature_id, feature_name FROM {schema}.feature_name_lut WHERE sid = :sid AND tid = :tid ORDER BY feature_id"
            )
            result = session.execute(query, {"sid": sid, "tid": tid})
            
            # Create dictionary with id as key and name as value
            feature_lut = {row[0]: row[1] for row in result.fetchall()}
            
            if logger:
                logger.info(f"Loaded {len(feature_lut)} feature names from lookup table for sid={sid}, tid={tid}")
            return feature_lut
            
    except Exception as e:
        if logger:
            logger.error(f"Error fetching feature name lookup table: {e}")
        return {}


def get_or_create_version_id(db_sql: PSQLConnection, schema: str, version_name: str, feature_version: str, sid: int, tid: int, logger=None) -> int:  # signature with the config version
    """Get step_version_id for (step_version_name, feature_version, sid, tid) from feature_version_lut, or create it; raises on a DB error."""
    if db_sql is None:  # no connection
        if logger:  # only when a logger was given
            logger.warning("No database connection available for version lookup")  # tell why nothing was looked up
        return None  # nothing to look up

    from sqlalchemy import text  # build the queries

    with db_sql.session() as session:  # one session for select and insert
        # First, try to get existing step_version_id
        select_query = text(  # row of this exact combination
            f"SELECT step_version_id FROM {schema}.feature_version_lut WHERE step_version_name = :step_version_name AND feature_version = :feature_version AND sid = :sid AND tid = :tid"  # select of the exact four-value combination
        )  # end of the select
        result = session.execute(select_query, {"step_version_name": version_name, "feature_version": feature_version, "sid": sid, "tid": tid})  # run the select
        row = result.fetchone()  # None when the combination has no row

        if row:  # the combination exists
            version_id = row[0]  # its id
            if logger:  # only when a logger was given
                logger.info(f"Found existing step_version_id {version_id} for step_version_name '{version_name}', feature_version '{feature_version}', sid={sid}, tid={tid}")  # report the match
            return version_id  # nothing inserted
        else:  # the combination is new
            # Get the maximum step_version_id for this sid and tid, then add 1
            max_query = text(  # highest id of this survey
                f"SELECT COALESCE(MAX(step_version_id), 0) FROM {schema}.feature_version_lut WHERE sid = :sid AND tid = :tid"  # highest id for this sid and tid
            )  # end of the max query
            max_result = session.execute(max_query, {"sid": sid, "tid": tid})  # run the max query
            max_version_id = max_result.fetchone()[0]  # current maximum, 0 for an empty table
            new_version_id = max_version_id + 1  # next free id

            # Insert the new combination with the calculated step_version_id
            insert_query = text(  # row for the new combination
                f"INSERT INTO {schema}.feature_version_lut (step_version_id, step_version_name, feature_version, sid, tid) VALUES (:step_version_id, :step_version_name, :feature_version, :sid, :tid)"  # insert of the four values with the new id
            )  # end of the insert
            session.execute(insert_query, {"step_version_id": new_version_id, "step_version_name": version_name, "feature_version": feature_version, "sid": sid, "tid": tid})  # run the insert
            session.commit()  # persist the row

            if logger:  # only when a logger was given
                logger.info(f"Created new step_version_id {new_version_id} for step_version_name '{version_name}', feature_version '{feature_version}', sid={sid}, tid={tid}")  # report the insert
            return new_version_id  # the new id
