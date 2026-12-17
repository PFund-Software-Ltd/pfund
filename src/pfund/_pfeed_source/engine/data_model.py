from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from pathlib import Path

from pfund._pfeed_source.base.data_model import PFundBaseDataModel
from pfund._pfeed_source.engine.data_handler import PFundEngineDataHandler


class PFundEngineDataModel(PFundBaseDataModel):
    DataHandler: ClassVar[type[PFundEngineDataHandler]] = PFundEngineDataHandler  # ty: ignore[incompatible-mutable-override]

    @property
    def db_path(self) -> Path:
        return self.run_path / "pfund.db"
