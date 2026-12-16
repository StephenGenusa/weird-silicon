// SPDX-License-Identifier: MIT
#include <openssl/sha.h>
#include <zlib.h>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
struct Entry { uint32_t key, pair; int next; };
extern "C" int solve(const unsigned char* zero, int n, const int* off, const int* len,
                    const int* count, const unsigned char* pool, uint32_t crc,
                    const unsigned char* digest, int* solution, double* times) {
    const auto start=Clock::now();
    auto stamp=[&](){return chrono::duration<double,milli>(Clock::now()-start).count();};
    vector<unsigned char> file(zero,zero+n);
    auto checksum=[&](){return uint32_t(crc32(0,file.data(),n));};
    const uint32_t base=checksum(), goal=crc^base;
    vector<uint32_t> delta[4];
    const unsigned char* ptr[4];
    auto put=[&](int h,int i){memcpy(file.data()+off[h],ptr[h]+i*len[h],len[h]);};
    for(int h=0;h<4;h++){
        ptr[h]=pool;
        auto blank=crc32(0,zero+off[h],len[h]);
        uint32_t basis[32];
        for(int b=0;b<32;b++) basis[b]=crc32_combine(1u<<b,0,n-off[h]-len[h]);
        for(int i=0;i<count[h];i++){
            uint32_t local=crc32(0,ptr[h]+i*len[h],len[h])^blank, shifted=0;
            while(local){shifted^=basis[__builtin_ctz(local)]; local&=local-1;}
            delta[h].push_back(shifted);
        }
        pool+=count[h]*len[h];
        memset(file.data()+off[h],0,len[h]);
    }
    times[0]=stamp();
    int size=1;
    while(size<count[0]*count[1]*2) size*=2;
    vector<int> head(size,-1);
    vector<Entry> table;
    table.reserve(count[0]*count[1]);
    auto bucket=[&](uint32_t k){return (k^(k>>16))&(size-1);};
    for(int i=0;i<count[0];i++){
        for(int j=0;j<count[1];j++){
            auto k=delta[0][i]^delta[1][j], b=bucket(k);
            table.push_back({k,uint32_t(i<<16|j),head[b]});
            head[b]=int(table.size())-1;
        }
        if(count[0]==256 && (i+1)%32==0) times[3+i/32]=stamp();
    }
    times[1]=stamp();
    int hits=0;
    for(int a=0;a<count[2];a++){
        for(int b=0;b<count[3];b++){
            uint32_t k=goal^delta[2][a]^delta[3][b];
            for(int e=head[bucket(k)];e!=-1;e=table[e].next){
                if(table[e].key!=k) continue;
                hits++;
                int idx[4]={int(table[e].pair>>16),int(table[e].pair&65535),a,b};
                for(int h=0;h<4;h++) put(h,idx[h]);
                if(checksum()!=crc) return -1;
                unsigned char actual[32];
                SHA256(file.data(),n,actual);
                if(!memcmp(actual,digest,32)) memcpy(solution,idx,sizeof(idx));
            }
        }
        if(count[2]==256 && (a+1)%32==0) times[11+a/32]=stamp();
    }
    times[2]=stamp();
    return hits;
}
