#include "indices/origin_index.h"
#include <fstream>
#include <iostream>
int main(int argc,char**argv){
 if(argc!=6)return 2;
 Relation r;std::ifstream in(argv[1]);int s,e;
 while(in>>s>>e)r.emplace_back(r.size(),s,e);
 if(r.empty())return 3;
 r.calculateDistinctRatio();
 SummaryLayoutOptions o;o.per_bucket_bytes=std::stoull(argv[4]);o.total_bytes=std::stoull(argv[5]);
 OriginIndex index(r,std::stoul(argv[2]),std::stoul(argv[3]),o);
 auto m=index.getMemoryBreakdown();std::cout<<"{";
 for(size_t i=0;i<MemoryBreakdown::Count;++i){if(i)std::cout<<",";std::cout<<"\""<<MemoryBreakdown::name(i)<<"\":"<<m.bytes[i];}
 std::cout<<"}\n";
}
