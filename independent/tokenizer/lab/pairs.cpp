// Keep the original CT02 trie and copy policy bit-for-bit. Restrict each
// emitted reference to two consecutive positions in the expanded history.
#include "codec.cpp"

extern "C" int ct_pairs(const Table *table, const Byte *s, int n, Id *out, Id *scratch) {
    if (!n) return 0;
    const int expanded = table->tokenize(s, n, scratch);
    const int count = collapse(scratch, expanded, out);
    int packed = 0;
    for (int k=0; k<count; k++) {
        const int id = out[k];
        packed += id < STATIC ? 1 : (sizes[(id-STATIC)/WINDOW]+1)/2;
    }
    // Write back-to-front. A replacement always emits at least one ID and
    // never more than its uncompressed length, so this fits the output buffer.
    int dst=packed, pos=expanded;
    for (int k=count-1; k>=0; k--) {
        const int id = out[k];
        if (id < STATIC) {
            out[--dst] = Id(id);
            --pos;
            continue;
        }
        const int len = sizes[(id-STATIC)/WINDOW];
        if (len%2) out[--dst] = scratch[pos-1];
        const Id pair = Id(STATIC + (id-STATIC)%WINDOW);
        for (int j=0; j<len/2; j++) out[--dst]=pair;
        pos -= len;
    }
    return packed;
}

extern "C" int ct_pair_decode(const Table *t, const Id *s, int n, Byte *out, int cap) {
    for (int i=0; i<n; ++i)
        if (s[i] >= STATIC+WINDOW) return -1;
    return ct_decode(t,s,n,out,cap,true);
}
