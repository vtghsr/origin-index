#include "indices/origin_index.h"
#include "containers/input.h"
#include <getopt.h>

namespace {
uint64_t integer(const char* value, uint64_t maximum, bool allow_zero = false)
{
    const std::string text(value);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Expected an unsigned integer: " + text);
    const auto n = std::stoull(text);
    if ((!allow_zero && n == 0) || n > maximum)
        throw std::invalid_argument("Integer outside the supported range: " + text);
    return n;
}

void usage(std::ostream& out)
{
    out << "Usage: origin -w WIDTH -a FANOUT [-r RUNS] [OPTIONS] DATA QUERIES\n"
        << "Static closed-interval overlap queries; integer endpoints.\n"
        << "  -w WIDTH     Positive partition width\n"
        << "  -a FANOUT    Materialization interval, 1..255\n"
        << "  -r RUNS      Runs per query (default 1)\n"
        << "  -o ALL       Optional; ALL is the only implementation\n"
        << "  --summary-policy adaptive|legacy|binary (default adaptive)\n"
        << "  --summary-bucket-mb N  Per-bucket summary budget in MiB (default 64)\n"
        << "  --summary-total-mb N   Total summary budget in MiB (default 256)\n"
        << "  -h, --help   Show this help\n";
}
}

int main(int argc, char** argv)
{
    try {
        uint32_t width = 0, runs = 1;
        uint8_t alpha = 0;
        SummaryLayoutOptions options;
        const option long_options[] = {
            {"help", no_argument, nullptr, 'h'},
            {"summary-policy", required_argument, nullptr, 1000},
            {"summary-bucket-mb", required_argument, nullptr, 1001},
            {"summary-total-mb", required_argument, nullptr, 1002},
            {nullptr, 0, nullptr, 0}
        };
        opterr = 0;
        int c;
        while ((c = getopt_long(argc, argv, "hw:a:r:o:", long_options, nullptr)) != -1) {
            switch (c) {
            case 'h': usage(std::cout); return 0;
            case 'w': width = integer(optarg, INT_MAX); break;
            case 'a': alpha = integer(optarg, 255); break;
            case 'r': runs = integer(optarg, INT_MAX); break;
            case 'o':
                if (std::string(optarg) != "ALL" && std::string(optarg) != "all")
                    throw std::invalid_argument("Only ALL is supported");
                break;
            case 1000:
                if (std::string(optarg) == "adaptive") options.policy = SummaryLayoutOptions::Policy::Adaptive;
                else if (std::string(optarg) == "legacy") options.policy = SummaryLayoutOptions::Policy::Legacy;
                else if (std::string(optarg) == "binary") options.policy = SummaryLayoutOptions::Policy::Binary;
                else throw std::invalid_argument("Unknown summary policy");
                break;
            case 1001:
            case 1002: {
                const size_t bytes = integer(optarg, SIZE_MAX / (1024 * 1024), true) * (1024 * 1024);
                if (c == 1001) options.per_bucket_bytes = bytes;
                else options.total_bytes = bytes;
                break;
            }
            default: throw std::invalid_argument("Unknown option or missing option value; use --help");
            }
        }
        if (argc - optind != 2 || !width || !alpha)
            throw std::invalid_argument("Required: -w WIDTH -a FANOUT DATA QUERIES; use --help");

        Relation data;
        data.load(argv[optind]);
        data.calculateDistinctRatio();
        // Read and validate queries before timing any index operation.
        std::vector<RangeQuery> queries;
        long double extent_sum = 0;
        readIntegerIntervals(argv[optind + 1], [&](Timestamp start, Timestamp end) {
            extent_sum += int64_t(end) - start;
            queries.emplace_back(queries.size(), start, end);
        });
        if (queries.empty()) throw std::invalid_argument("Query file is empty");

        Timer timer;
        timer.start();
        OriginIndex index(data, width, alpha, options);
        const double index_time = timer.stop();
        const uint64_t index_bytes = index.indexOwnedBytes();
        std::vector<ResultRangeView> views;
        uint64_t total_result = 0;
        double query_seconds = 0;
        for (const auto& query : queries) {
            for (uint32_t run = 0; run < runs; ++run) {
                timer.start();
                index.execute_Overlaps_View(query, views);
                query_seconds += timer.stop();
            }
            // Checksum consumption is outside the timed view-emission path.
            uint64_t checksum = 0;
            for (const auto& view : views)
                for (uint32_t i = 0; i < view.len; ++i) checksum ^= view.getId(i);
            // Preserve the benchmark convention: sum of per-query XORs.
            total_result += checksum;
        }
        const double total_time = query_seconds / runs;
        const double average_time = total_time / queries.size();
        const int64_t domain = int64_t(data.gend) - data.gstart;
        const double avg_interval = domain ? data.avgRecordExtent * 100.0 / domain : 0.0;
        const double avg_query = domain ? extent_sum * 100.0L / queries.size() / domain : 0.0;
        std::cout << "Input\n"
            << "  Num of intervals                 : " << data.size() << '\n'
            << "  Domain size                      : " << domain << '\n'
            << std::fixed << std::setprecision(6)
            << "  Avg interval extent [%]          : " << avg_interval << "\n\n"
            << "Index\n"
            << "  Optimizations                    : ALL\n"
            << "  Index size [Bytes]               : " << index_bytes << '\n'
            << std::setprecision(9)
            << "  Indexing time [secs]             : " << index_time << "\n\n"
            << "Queries\n"
            << "  Num of runs per query            : " << runs << '\n'
            << "  Num of queries                   : " << queries.size() << '\n'
            << std::setprecision(6)
            << "  Avg query extent [%]             : " << avg_query << '\n'
            << "  Total result [XOR]               : " << total_result << '\n'
            << std::setprecision(9)
            << "  Total querying time [secs]       : " << total_time << '\n'
            << "  Avg querying time [secs]         : " << average_time << '\n'
            << std::setprecision(6)
            << "  Throughput [queries/sec]         : " << (total_time > 0 ? queries.size() / total_time : 0.0) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
