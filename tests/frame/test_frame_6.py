import io
import os
import pytest
import threading
import lz4.frame as lz4frame

test_data = [
    b'',
    (128 * (32 * os.urandom(32))),
    (5 * 128 * os.urandom(1024)),
]


@pytest.fixture(
    params=test_data,
    ids=[
        'data' + str(i) for i in range(len(test_data))
    ]
)
def data(request):
    return request.param


compression_levels = [
    (lz4frame.COMPRESSIONLEVEL_MIN),
    # (lz4frame.COMPRESSIONLEVEL_MINHC),
    # (lz4frame.COMPRESSIONLEVEL_MAX),
]


@pytest.fixture(
    params=compression_levels
)
def compression_level(request):
    return request.param


def test_lz4frame_open_write(tmp_path, data):
    thread_id = threading.get_native_id()
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='wb') as fp:
        fp.write(data)


def test_lz4frame_open_write_read_defaults(tmp_path, data):
    thread_id = threading.get_native_id()
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='wb') as fp:
        fp.write(data)
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='r') as fp:
        data_out = fp.read()
    assert data_out == data


def test_lz4frame_open_write_read_text(tmp_path):
    data = u'This is a test string'
    thread_id = threading.get_native_id()
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='wt') as fp:
        fp.write(data)
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='rt') as fp:
        data_out = fp.read()
    assert data_out == data


def test_lz4frame_open_write_read_text_iter(tmp_path):
    data = u'This is a test string'
    thread_id = threading.get_native_id()
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='wt') as fp:
        fp.write(data)
    data_out = ''
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='rt') as fp:
        for line in fp:
            data_out += line
    assert data_out == data


def test_lz4frame_open_write_read(
        tmp_path,
        data,
        compression_level,
        block_linked,
        block_checksum,
        block_size,
        content_checksum,
        auto_flush,
        store_size,
        return_bytearray):

    kwargs = {}

    if store_size is True:
        kwargs['source_size'] = len(data)

    kwargs['compression_level'] = compression_level
    kwargs['block_size'] = block_size
    kwargs['block_linked'] = block_linked
    kwargs['content_checksum'] = content_checksum
    kwargs['block_checksum'] = block_checksum
    kwargs['auto_flush'] = auto_flush
    kwargs['return_bytearray'] = return_bytearray
    kwargs['mode'] = 'wb'

    thread_id = threading.get_native_id()
    with lz4frame.open(tmp_path / f'testfile_{thread_id}', **kwargs) as fp:
        fp.write(data)

    with lz4frame.open(tmp_path / f'testfile_{thread_id}', mode='r') as fp:
        data_out = fp.read()

    assert data_out == data


def test_lz4frame_flush(tmp_path):
    data_1 = b"This is a..."
    data_2 = b" test string!"
    thread_id = threading.get_native_id()

    with lz4frame.open(tmp_path / f"testfile_{thread_id}", mode="w") as fp_write:
        fp_write.write(data_1)
        fp_write.flush()

        fp_write.write(data_2)

        with lz4frame.open(tmp_path / f"testfile_{thread_id}", mode="r") as fp_read:
            assert fp_read.read() == data_1

        fp_write.flush()

        with lz4frame.open(tmp_path / f"testfile_{thread_id}", mode="r") as fp_read:
            assert fp_read.read() == data_1 + data_2


def test_lz4frame_short_writes(auto_flush, return_bytearray):
    class ShortWriter(io.BytesIO):
        def write(self, data):
            return super().write(data[:3])

    output = ShortWriter()
    with lz4frame.open(output, 'wb', auto_flush=auto_flush,
                       return_bytearray=return_bytearray) as fp:
        assert fp.write(b'first') == 5
        fp.flush()
        assert fp.write(b'second') == 6
        assert fp.tell() == 11
    with lz4frame.open(io.BytesIO(output.getvalue()), 'rb') as fp:
        assert fp.read() == b'firstsecond'


@pytest.mark.parametrize('count', [0, None, -1, 100])
def test_lz4frame_invalid_write_count(count):
    class StalledWriter(io.BytesIO):
        def write(self, data):
            return count

    output = StalledWriter()
    with pytest.raises(BlockingIOError if count is None else OSError):
        with lz4frame.open(output, 'wb') as fp:
            fp.write(b'data')
    assert not output.closed


def test_lz4frame_stops_after_write_error():
    class FailedWriter(io.BytesIO):
        def write(self, data):
            if self.tell():
                raise OSError('write failed')
            return super().write(data)

    output = FailedWriter()
    fp = lz4frame.open(output, 'wb', auto_flush=True)
    with pytest.raises(OSError, match='write failed'):
        fp.write(b'data')
    assert fp.closed
    fp.close()
    assert not output.closed
