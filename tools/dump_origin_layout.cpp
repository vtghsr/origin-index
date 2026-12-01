// Compile from the ORIGIN root with the same compiler/options as the index.
// No index objects are constructed; dynamic payload counts are NOT measured.
#include "indices/origin_index.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <memory>
#include <vector>

static void json_string(const std::string& s) {
    std::cout << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') std::cout << '\\' << c;
        else if (c < 32) std::cout << "\\u" << std::hex << std::setw(4)
                                 << std::setfill('0') << int(c) << std::dec;
        else std::cout << c;
    }
    std::cout << '"';
}

template<class T> static void type(const char* name, bool last=false) {
    std::cout << "    "; json_string(name);
    std::cout << ": {\"sizeof\": " << sizeof(T) << ", \"alignof\": " << alignof(T)
              << "}" << (last ? "\n" : ",\n");
}

int main() {
    std::cout << "{\n  \"schema_version\": 1,\n  \"compiler\": ";
    json_string(__VERSION__);
    std::cout << ",\n  \"cplusplus\": " << __cplusplus;
#if defined(__GLIBCXX__)
    std::cout << ",\n  \"libstdcxx_version\": " << __GLIBCXX__;
#endif
#if defined(_GLIBCXX_USE_CXX11_ABI)
    std::cout << ",\n  \"libstdcxx_cxx11_abi\": " << _GLIBCXX_USE_CXX11_ABI;
#endif
#if defined(_LIBCPP_VERSION)
    std::cout << ",\n  \"libcpp_version\": " << _LIBCPP_VERSION;
#endif
#if defined(__linux__)
    std::cout << ",\n  \"platform\": \"linux\"";
#elif defined(__APPLE__)
    std::cout << ",\n  \"platform\": \"apple\"";
#endif
    std::cout << ",\n  \"query_stats_enabled\": " << 0;
    std::cout << ",\n  \"notes\": \"sizeof includes embedded vector and unique_ptr headers; excludes their dynamic payloads and allocator overhead. Count a rank adapter once, not again as its embedded BitVector.\",\n  \"types\": {\n";
    type<void*>("pointer");
    type<size_t>("size_t");
    type<RecordId>("RecordId");
    type<Timestamp>("Timestamp");
    type<uint8_t>("uint8_t");
    type<uint16_t>("uint16_t");
    type<uint32_t>("uint32_t");
    type<uint64_t>("uint64_t");
    type<std::unique_ptr<BitvectorInterface>>("rank_unique_ptr");
    type<std::vector<uint32_t>>("vector_uint32_header");
    type<OriginIndex>("OriginIndex");
    type<EpOffMeta>("EpOffMeta");
    type<CacheOffMeta>("CacheOffMeta");
    type<CompressSpRangeEntry>("CompressSpRangeEntry");
    type<StartpointBucket_Simple>("StartpointBucket_Simple");
    type<StartpointBucket_SimpleSkip>("StartpointBucket_SimpleSkip");
    type<StartpointBucket_FirstBlock_Simple>("StartpointBucket_FirstBlock_Simple");
    type<StartpointBucket_FirstBlock_SimpleSkip>("StartpointBucket_FirstBlock_SimpleSkip");
    type<StartpointBucket_FirstBlockTail>("StartpointBucket_FirstBlockTail");
    type<StartpointBucket_MidTailCache>("StartpointBucket_MidTailCache");
    type<StartpointBucket_Agg>("StartpointBucket_Agg");
    type<StartpointBucket_AggLast>("StartpointBucket_AggLast");
    type<DenseBitvectorAdapter>("DenseBitvectorAdapter");
    type<SparseBitvectorAdapter>("SparseBitvectorAdapter");
    type<BitVector>("BitVector");
    type<SparseBitvector>("SparseBitvector",true);
    std::cout << "  }\n}\n";
}
