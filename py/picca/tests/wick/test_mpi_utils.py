"""Process and work-split utilities of the Wick drivers (serial)."""

import mmap
import sys

import numpy as np
import pytest

from picca.wick.mpi_utils import anonymous_memory_mb, contiguous_cost_range

# 256 MiB: large compared with the fluctuations of the interpreter's own memory.
SIZE_MB = 256


def resident_set_mb():
    """Return VmRSS of the calling process in MiB (Linux).

    Returns
    -------
    float
    """
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return float("nan")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
def test_anonymous_memory_excludes_mapped_files(tmp_path):
    """Pages of a memory-mapped file are resident but not anonymous; arrays are both.

    This is the distinction used by the driver memory guards: the S_f disk cache is
    read through memory maps shared by the ranks of a node.
    """
    if np.isnan(anonymous_memory_mb()):
        pytest.skip("RssAnon not available")
    filename = tmp_path / "mapped.bin"
    with open(filename, "wb") as file:
        file.truncate(SIZE_MB * 1024**2)

    # Touch every page of a file-backed map.
    with open(filename, "rb") as file:
        mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        anonymous_before, resident_before = anonymous_memory_mb(), resident_set_mb()
        view = np.frombuffer(mapped, dtype=np.uint8)
        assert int(view[:: mmap.PAGESIZE].sum()) == 0
        assert resident_set_mb() - resident_before > 0.75 * SIZE_MB
        assert anonymous_memory_mb() - anonymous_before < 0.25 * SIZE_MB
        del view
        mapped.close()

    # A filled numpy array is anonymous memory.
    before = anonymous_memory_mb()
    array = np.ones(SIZE_MB * 1024**2 // 8)
    assert anonymous_memory_mb() - before > 0.75 * SIZE_MB
    del array


def test_contiguous_cost_ranges_cover_catalogue():
    """Contiguous rank ranges partition the forests and balance the cost."""
    costs = np.random.default_rng(3).uniform(0.5, 2.0, size=101)
    ranges = [contiguous_cost_range(costs, rank, 7) for rank in range(7)]
    assert ranges[0][0] == 0 and ranges[-1][1] == len(costs)
    assert all(left[1] == right[0] for left, right in zip(ranges[:-1], ranges[1:]))
    loads = [costs[start:stop].sum() for start, stop in ranges]
    assert max(loads) < costs.sum() / 7 + costs.max()


class TripleSumComm:
    """Stand-in communicator of three ranks holding identical arrays.

    ``Allreduce(IN_PLACE, buffer, op)`` multiplies the buffer by three, the sum
    over three identical ranks, and records the size of every reduced message.
    """

    def __init__(self):
        """Start with no recorded messages."""
        self.sizes = []

    def Allreduce(self, sendbuf, recvbuf, op=None):  # noqa: N802 (mpi4py name)
        """Replace ``recvbuf`` by three times its value, in place."""
        recvbuf *= 3
        self.sizes.append(recvbuf.size)


def test_allreduce_in_slices_covers_every_element():
    """Every element is reduced exactly once, in messages of bounded size."""
    pytest.importorskip("mpi4py")
    from picca.wick.mpi_utils import allreduce_in_slices

    array = np.arange(1000.0).reshape(40, 25)
    expected = 3 * array
    comm = TripleSumComm()
    # 1e-3 MiB = 131 float64 per message.
    allreduce_in_slices(array, comm, slice_mb=1e-3)
    np.testing.assert_array_equal(array, expected)
    assert max(comm.sizes) == 131 and sum(comm.sizes) == array.size

    allreduce_in_slices(array, None)
    np.testing.assert_array_equal(array, expected)
    with pytest.raises(ValueError, match="contiguous"):
        allreduce_in_slices(np.zeros((4, 4))[:, ::2], comm)
