#pragma once
#include "../origin_types.h"

// Both files contain exactly two integer endpoints per nonempty line.
template<class Consume>
void readIntegerIntervals(const char* path, Consume consume)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error(std::string("Cannot open file: ") + path);
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        std::istringstream row(line);
        int64_t start, end;
        std::string extra;
        if (!(row >> start >> end) || (row >> extra) || start < 0 || end < start ||
            end >= std::numeric_limits<Timestamp>::max())
            throw std::runtime_error(std::string(path) + ":" + std::to_string(line_number) +
                ": expected two integers with 0 <= start <= end < 2147483647");
        consume(static_cast<Timestamp>(start), static_cast<Timestamp>(end));
    }
    if (input.bad()) throw std::runtime_error(std::string("Read failed: ") + path);
}
