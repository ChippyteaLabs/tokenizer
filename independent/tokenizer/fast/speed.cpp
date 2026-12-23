// CT02 acceleration. Reuse the frozen table constructor and reference encoder.
#include "../lab/pairs.cpp"
#include <atomic>
#include <thread>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

// Precompute the best one- or two-byte match and transitions for the next byte.
struct Fast : Table {
    struct Short { Id best, page; };
    struct PairStart { Id best, width; int node; };
    std::array<PairStart,65536> start{};
    std::array<Short,65536> prefix{};
    std::vector<int> pages;
    Fast(const Byte *s,int n):Table(s,n) {
        pages.resize(256);
        for(int k=0;k<65536;k++) {
            const int p=pairs[k];
            auto &a=prefix[k];
            a.best=trie[p].id ? trie[p].id : trie[first[k>>8]].id;
            start[k]={a.best,Id(bytes[offsets[a.best]]),p};
            if(!trie[p].base) continue;
            const int start=int(pages.size());
            if(start/256>65535) throw std::runtime_error("too many pages");
            a.page=Id(start/256);
            pages.resize(start+256);
            for(int j=0;j<256;j++){
                int q=trie[p].base+j;
                if(trie[q].parent==p) pages[start+j]=q;
            }
        }
    }

    // Fuse the initial two transitions and the fallback for a prefix with no ID.
    int direct(const Byte *s,int n,Id *out) const {
        int count=0, i=0;
        while(i+1<n){
            const auto a=start[s[i]*256+s[i+1]];
            int k=i+2;
            i+=a.width;
            int node=a.node;
            Id best=a.best;
            while(node && k<n){
                const int next=trie[node].base+s[k++];
                const Node t=trie[next];
                if(t.parent!=node) break;
                if(t.id){best=t.id;i=k;}
                node=next;
            }
            out[count++]=best;
        }
        if(i<n) out[count++]=trie[first[s[i]]].id;
        return count;
    }

    int scan(const Byte *s,int n,Id *out) const {
        int count=0;
        for(int i=0;i<n;) {
            int start=i;
            if(i+1==n) {out[count++]=trie[first[s[i]]].id;break;}
            const auto a=prefix[s[i]*256+s[i+1]];
            Id best=a.best;
            i+=bytes[offsets[best]];
            if(a.page && start+2<n) {
                int node=pages[256*a.page+s[start+2]];
                for(int k=start+2;node;){
                    const Node t=trie[node];
                    if(t.id){best=t.id;i=k+1;}
                    if(!t.base || ++k==n)break;
                    int next=t.base+s[k];
                    if(trie[next].parent!=node) break;
                    node=next;
                }
            }
            out[count++]=best;
        }
        return count;
    }
};

// Emit two-position references directly while preserving the original match
// lengths, odd literal tails, skipped starts and hash collisions.
int fused(const Id *s,int n,Id *out) {
    int last[8192]={};
    auto slot=[&](int i){return ((uint32_t(s[i])*2654435761u)^(uint32_t(s[i+1])*2246822519u))>>19;};
    constexpr Byte lengths[]={0,1,2,3,4,5,6,7,8,8,8,8,12,12,12,12,16,16,16,16,16,16,16,16,24};
    int count=0,i=0;
    while(i+1<n) {
        int h=slot(i), j=last[h]-1;
        last[h]=i+1;
        if(j<0 || i-j>WINDOW || s[i]!=s[j] || s[i+1]!=s[j+1]){
            out[count++]=s[i++];
            continue;
        }
        int length=2;
        while(length<24 && length<n-i && s[i+length]==s[j+length]) ++length;
        length=lengths[length];
        const Id pair=Id(STATIC+i-j-1);
        for(int a=0;a<length/2;++a) out[count++]=pair;
        if(length&1) out[count++]=s[i+length-1];
        const int end=i+length;
        for(++i;i<end;++i) if(i+1<n)last[slot(i)]=i+1;
    }
    if(i<n) out[count++]=s[i];
    return count;
}

extern "C" {
Fast *fast_new(const Byte *s,int n){
    if(n<4 || std::memcmp(s,"CT02",4)) return nullptr;
    try {return new Fast(s,n);} catch(...){return nullptr;}
}
}
