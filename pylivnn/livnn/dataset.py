#
# Use is subject to license terms, as specified in the LICENSE file.
#

from livnn.dataset_base import DatasetBase, DatasetItem


class Dataset(DatasetBase):
    def add(self, item: DatasetItem | list[DatasetItem]):
        """
        Add an item to the dataset.
        """

        items = item if isinstance(item, (list, tuple)) else (item,)
        for item in items:
            super().add(item)
