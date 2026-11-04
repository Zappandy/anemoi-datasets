# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from anemoi.datasets.compat import zarr_open, zarr_version
from anemoi.datasets.create.dataset import Dataset

FORMATS = ["zarr2", pytest.param("zarr3", marks=pytest.mark.skipif(zarr_version < 3, reason="requires zarr-python>=3"))]


@pytest.mark.parametrize("format", FORMATS)
def test_done_flags_one_chunk_per_group(tmp_path, format: str) -> None:
    """Each group flag has its own chunk.

    Parallel ``load --part`` jobs mark different groups as done. With one chunk per flag they write
    different chunk files, so the flags stay correct whether or not file locking works across nodes,
    which depends on the file system and how it is mounted.
    """
    path = str(tmp_path / "flags.zarr")
    Dataset(path, create=True, format=format).initialise_done_flags(17)

    dataset = Dataset(path, update=True)
    dataset.mark_done(3)
    dataset.mark_done(16)

    flags = zarr_open(path, "r")["_build"]["flags"]
    assert flags.chunks == (1,)
    assert [i for i, done in enumerate(flags[:]) if done] == [3, 16]
    assert dataset.is_done(3) and not dataset.is_done(4)
