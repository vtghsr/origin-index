#pragma once


#include <array>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <unistd.h>
#include <tuple>
#include <unordered_map>
#include <climits>
#include <bitset>
#include <set>
#include <cstdint>
#include <cassert>
#include <functional>
#include <iomanip>
#include <numeric>
#include <map>
#include <random>
#include <stdexcept>

#include <cstddef>
#include <memory>
#include <sstream>

using namespace std;



typedef int RecordId;
typedef int Timestamp;
typedef uint32_t CompressedVal;

class Record;
class RecordStart;
class RecordEnd;

enum class ResultViewType : uint8_t
{
    RECORD_ID,
    RECORD,
    RECORD_START,
    RECORD_END,
};

struct ResultRangeView
{
    union
    {
        const RecordId* id_begin;
        const Record* record_begin;
        const RecordStart* start_begin;
        const RecordEnd* end_begin;
    };

    uint32_t len;
    ResultViewType type;

    ResultRangeView(
        const RecordId* begin,
        uint32_t length)
        : id_begin(begin),
          len(length),
          type(ResultViewType::RECORD_ID)
    {
    }

    ResultRangeView(
        const Record* begin,
        uint32_t length)
        : record_begin(begin),
          len(length),
          type(ResultViewType::RECORD)
    {
    }

    ResultRangeView(
        const RecordStart* begin,
        uint32_t length)
        : start_begin(begin),
          len(length),
          type(ResultViewType::RECORD_START)
    {
    }

    ResultRangeView(
        const RecordEnd* begin,
        uint32_t length)
        : end_begin(begin),
          len(length),
          type(ResultViewType::RECORD_END)
    {
    }

	RecordId getId(uint32_t offset) const;
};

struct IdRangeView
{
    const RecordId* begin;
    uint32_t len;
    IdRangeView()
    {

    };
    IdRangeView(const RecordId* b, uint32_t l)
    {
        begin = b;
        len = l;
    };
};

struct StabbingQuery
{
    size_t id;
    Timestamp point;

    StabbingQuery()
    {

    };
    StabbingQuery(size_t i, Timestamp p)
    {
        id = i;
        point = p;
    };
};

struct RangeQuery
{
    size_t id;
    Timestamp start, end;

    RangeQuery()
    {

    };
    RangeQuery(size_t i, Timestamp s, Timestamp e)
    {
        id = i;
        start = s;
        end = e;
    };
};

class Timer
{
private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_time, stop_time;

public:
    Timer()
    {
        start();
    }

    void start()
    {
        start_time = Clock::now();
    }

    double getElapsedTimeInSeconds()
    {
        return std::chrono::duration<double>(stop_time - start_time).count();
    }

    double stop()
    {
        stop_time = Clock::now();
        return getElapsedTimeInSeconds();
    }
};

