// Greedy byte trie. The optional copy stage references previous *expanded* IDs
// in the same input. No state survives a call. Little-endian IDs on Apple silicon.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

using Id = uint16_t;
using Byte = uint8_t;
constexpr int STATIC = 55296, WINDOW = 1024;
constexpr int sizes[] = {2,3,4,5,6,7,8,12,16,24};
static_assert(STATIC + std::size(sizes)*WINDOW == 65536);

struct Node {
    int base = 0, parent = 0;
    Id id = 0;
};
struct Entry {
    std::map<Byte,int> edges;
    Id id = 0;
};
struct Table {
    std::vector<Node> trie;
    std::vector<Byte> bytes;
    std::vector<int> offsets;
    std::array<int,256> first{};
    std::array<int,65536> pairs{};

    Table(const Byte *data,int n) : bytes(data,data+n), offsets(STATIC,0) {
        std::vector<Entry> tmp(2);
        int pos = 4;
        for(int id=3;id<STATIC;id++){
            if(pos>=n || !data[pos] || data[pos]>40 || pos+data[pos]>=n)
                throw std::runtime_error("bad table");
            offsets[id]=pos;
            int end = pos+1+data[pos], node = 1;
            for(++pos;pos<end;pos++){
                auto edge = tmp[node].edges.emplace(data[pos],int(tmp.size()));
                node = edge.first->second;
                if(edge.second) tmp.emplace_back();
            }
            if(tmp[node].id) throw std::runtime_error("duplicate");
            tmp[node].id=Id(id);
        }
        if(pos!=n) throw std::runtime_error("trailing bytes");
        // Pack sibling groups into a shared transition table.
        trie.resize(512);
        trie[1].parent=-1;
        int free_slot=2;
        std::vector<int> index(tmp.size());
        index[1]=1;
        for(size_t i=1;i<tmp.size();i++){
            const auto &edges=tmp[i].edges;
            int p=index[i];
            trie[p].id=tmp[i].id;
            if(edges.empty()) continue;
            while(trie[free_slot].parent) free_slot++;
            int base=std::max(2,free_slot-int(edges.begin()->first));
            for(;;base++){
                if(size_t(base+257)>=trie.size()) trie.resize(trie.size()*2);
                bool available=true;
                for(auto [ch,_]:edges)
                    if(trie[base+ch].parent) {available=false;break;}
                if(available) break;
            }
            trie[p].base=base;
            for(auto [ch,q]:edges) {
                index[q]=base+ch;
                trie[base+ch].parent=p;
            }
        }
        for(int b=0;b<256;b++){
            int i=first[b]=trie[1].base+b;
            if(trie[i].parent!=1 || !trie[i].id) throw std::runtime_error("missing byte");
            for(int c=0;c<256;c++){
                int j=trie[i].base+c;
                if(trie[i].base && trie[j].parent==i) pairs[b*256+c]=j;
            }
        }
    }

    int tokenize(const Byte *s,int n,Id *out) const {
        int count=0;
        for(int i=0;i<n;){
            int start=i++;
            Id best=trie[first[s[start]]].id;
            int node=i<n ? pairs[256*s[start]+s[i]] : 0;
            for(int k=i;node;){
                Node t=trie[node];
                if(t.id) {best=t.id;i=k+1;}
                if(!t.base || ++k==n) break;
                int next=t.base+s[k];
                if(trie[next].parent!=node) break;
                node=next;
            }
            out[count++]=best;
        }
        return count;
    }
};

int collapse(const Id *s,int n,Id *out) {
    int last[8192]={};
    auto slot=[&](int i){return ((uint32_t(s[i])*2654435761u)^(uint32_t(s[i+1])*2246822519u))>>19;};
    int count=0;
    for(int i=0;i<n;){
        int end=i+1;
        Id id=s[i];
        if(end<n){
            int j=last[slot(i)]-1;
            if(j>=0 && i-j<=WINDOW && s[i]==s[j] && s[i+1]==s[j+1]){
                int length=2;
                while(length<24 && length<n-i && s[i+length]==s[j+length]) length++;
                int code=9;
                while(sizes[code]>length) code--;
                id=Id(STATIC+WINDOW*code+(i-j)-1);
                end=i+sizes[code];
            }
        }
        out[count++]=id;
        while(i<end) {
            if(i+1<n) last[slot(i)]=i+1;
            i++;
        }
    }
    return count;
}

extern "C" {
Table *ct_new(const Byte *data,int n){
    if(n<4 || std::memcmp(data,"CT02",4)) return nullptr;
    try {return new Table(data,n);} catch(...){return nullptr;}
}
void ct_free(Table *t){delete t;}
int ct_memory(const Table *t){
    return int(sizeof(Table)+t->bytes.capacity()+t->offsets.capacity()*sizeof(int)+t->trie.capacity()*sizeof(Node));
}
int ct_encode(const Table *t,const Byte *s,int n,Id *out,Id *tmp){
    if(!tmp) return t->tokenize(s,n,out);
    int count=t->tokenize(s,n,tmp);
    return collapse(tmp,count,out);
}
int ct_decode(const Table *t,const Id *s,int n,Byte *out,int cap,bool copy){
    Id history[WINDOW];
    int written=0, total=0;
    for(int i=0;i<n;i++){
        int id=s[i], distance=0, length=1;
        if(id<3) return -1;
        if(id>=STATIC){
            if(!copy) return -1;
            distance=(id-STATIC)%WINDOW+1;
            if(distance>total) return -1;
            length=sizes[(id-STATIC)/WINDOW];
        }
        for(int k=0;k<length;k++){
            int piece=distance ? history[(total-distance)%WINDOW] : id;
            history[total%WINDOW]=Id(piece);
            total++;
            const Byte *src=t->bytes.data()+t->offsets[piece];
            if(*src>cap-written) return -2;
            std::memcpy(out+written,src+1,*src);
            written+=*src;
        }
    }
    return written;
}
}
