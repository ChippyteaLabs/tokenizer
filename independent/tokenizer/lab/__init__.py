"""Research codec. Raw UTF-8 only. No checkpoint is compatible."""
import ctypes as c
import hashlib
import sys
import weakref
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home()/"Library/Caches/chippytea-tokenizer/lab"
TABLE_HASH = "524793d5538b5a2d8f5362b4be284f96fc8c42e3fc3be0b18e2d1229448d6a28"
LIMIT = 64*1024*1024


def library():
    so=c.CDLL(str(ROOT/"codec.dylib"))
    ptr=c.c_void_p
    num=c.c_int
    so.ct_new.argtypes=[c.c_char_p,num]
    so.ct_new.restype=ptr
    so.ct_free.argtypes=[ptr]
    so.ct_free.restype=None
    so.ct_memory.argtypes=[ptr]
    so.ct_encode.argtypes=[ptr,c.c_char_p,num,ptr,ptr]
    so.ct_decode.argtypes=[ptr,ptr,num,ptr,num,c.c_bool]
    return so


class Codec:
    def __init__(self, copy=False):
        if sys.byteorder!="little" or array("H").itemsize!=2:
            raise RuntimeError("need little endian 16-bit unsigned shorts")
        raw=(HERE/"static.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=TABLE_HASH:
            raise ValueError("table checksum")
        self.lib=library()
        self.handle=self.lib.ct_new(raw,len(raw))
        if not self.handle:
            raise ValueError("bad token table")
        weakref.finalize(self,self.lib.ct_free,self.handle)
        self.table_bytes=self.lib.ct_memory(self.handle)
        self.copy=copy
        self.vocab_size=65536 if copy else 55296

    def encode(self,text):
        raw=text.encode()
        n=len(raw)
        if n>LIMIT:
            raise ValueError("oversize input")
        out=array("H",[0])*n
        tmp=array("H",[0])*n if self.copy else None
        count=self.lib.ct_encode(self.handle,raw,n,out.buffer_info()[0],tmp.buffer_info()[0] if tmp else None)
        del out[count:]
        return out.tolist()

    def decode(self,ids):
        try:
            src=array("H",ids)
        except OverflowError as err:
            raise ValueError("ID outside uint16") from err
        if len(src)>LIMIT:
            raise ValueError("oversize input")
        cap=min(LIMIT,8*len(src)+64)
        while True:
            out=c.create_string_buffer(cap)
            count=self.lib.ct_decode(self.handle,src.buffer_info()[0],len(src),out,cap,self.copy)
            if count>=0:
                return out[:count].decode()
            if count==-1 or cap==LIMIT:
                raise ValueError("invalid code or decoded byte limit")
            cap=min(LIMIT,4*cap)
