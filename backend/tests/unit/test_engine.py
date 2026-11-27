from collections.abc import Callable

from proofmatch.adapters.db.engine import create_engine
from proofmatch.config.settings import Settings

SettingsFactory = Callable[..., Settings]


def test_engine_keeps_sql_parameters_out_of_error_messages(
    make_settings: SettingsFactory,
) -> None:
    # Parameters can carry request text; error messages end up in logs.
    engine = create_engine(make_settings())
    assert engine.sync_engine.hide_parameters is True
