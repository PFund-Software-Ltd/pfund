from __future__ import annotations

from pfeed.base.data_handler import BaseDataHandler, BaseDataMetadata

from pfund._pfeed_source.base.data_model import PFundBaseDataModel


class PFundBaseDataHandler[
    DataModelT: PFundBaseDataModel,
    MetadataT: BaseDataMetadata,
](BaseDataHandler[DataModelT, MetadataT]):
    """The base of pfund's data handlers."""
