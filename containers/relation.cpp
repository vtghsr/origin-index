#include "relation.h"
#include "input.h"

Record::Record()
{
}

Record::Record(RecordId id, Timestamp start, Timestamp end)
{
    this->id = id;
    this->start = start;
    this->end = end;
}

bool Record::operator < (const Record& rhs) const
{
    if (this->start == rhs.start)
        return this->end < rhs.end;
    else
        return this->start < rhs.start;
}

bool Record::operator >= (const Record& rhs) const
{
    return !((*this) < rhs);
}

void Record::print(const char c) const
{
    cout << c << this->id << ": [" << this->start << ".." << this->end << "]" << endl;
}

Record::~Record()
{
}

RecordStart::RecordStart()
{
}

RecordStart::RecordStart(RecordId id, Timestamp start)
{
    this->id = id;
    this->start = start;
}

bool RecordStart::operator < (const RecordStart& rhs) const
{
    if (this->start == rhs.start)
        return this->id < rhs.id;
    else
        return this->start < rhs.start;
}

bool RecordStart::operator >= (const RecordStart& rhs) const
{
    return !((*this) < rhs);
}

void RecordStart::print(const char c) const
{
    cout << c << this->id << ": [" << this->start << "..*]" << endl;
}

RecordStart::~RecordStart()
{
}

RecordEnd::RecordEnd()
{
}

RecordEnd::RecordEnd(RecordId id, Timestamp end)
{
    this->id = id;
    this->end = end;
}

bool RecordEnd::operator < (const RecordEnd& rhs) const
{

        return this->end < rhs.end;
}

bool RecordEnd::operator >= (const RecordEnd& rhs) const
{
    return !((*this) < rhs);
}

void RecordEnd::print(const char c) const
{
    cout << c << this->id << ": [*.." << this->end << "]" << endl;
}

RecordEnd::~RecordEnd()
{
}

TimestampPair::TimestampPair()
{

}

TimestampPair::TimestampPair(Timestamp start, Timestamp end)
{
    this->start = start;
    this->end   = end;
}

bool TimestampPair::operator < (const TimestampPair &rhs) const
{
    return this->start < rhs.start;
}

bool TimestampPair::operator >= (const TimestampPair &rhs) const
{
    return this->start >= rhs.start;
}

void TimestampPair::print(const char c) const
{
    cout << c << this->start << ": [*.." << this->end << "]" << endl;
}

TimestampPair::~TimestampPair()
{
}

Relation::Relation()
{
    this->gstart          = std::numeric_limits<Timestamp>::max();
    this->gend            = std::numeric_limits<Timestamp>::min();
    this->longestRecord   = std::numeric_limits<Timestamp>::min();
    this->avgRecordExtent = 0;
    this->distinct_start_count = this->distinct_end_count = 0;
    this->distinct_start_ratio = this->distinct_end_ratio = this->distinct_ratio = 0;
}

void Relation::load(const char *filename)
{
    clear();
    this->gstart = std::numeric_limits<Timestamp>::max();
    this->gend = std::numeric_limits<Timestamp>::min();
    this->longestRecord = 0;
    this->avgRecordExtent = 0;
    this->distinct_start_count = this->distinct_end_count = 0;
    this->distinct_start_ratio = this->distinct_end_ratio = this->distinct_ratio = 0;
    uint64_t sum = 0;
    readIntegerIntervals(filename, [&](Timestamp rstart, Timestamp rend) {
        if (size() >= static_cast<size_t>(std::numeric_limits<RecordId>::max()))
            throw std::invalid_argument("Too many intervals for 32-bit identifiers");
        emplace_back(static_cast<RecordId>(size()), rstart, rend);
        this->gstart = std::min(this->gstart, rstart);
        this->gend   = std::max(this->gend  , rend);
        this->longestRecord = std::max(this->longestRecord, rend-rstart+1);
        sum += rend-rstart;
    });
    if (empty()) throw std::invalid_argument("Data file is empty");
    this->avgRecordExtent = static_cast<double>(sum) / size();
}

void Relation::calculateDistinctRatio()
{
    if (empty()) throw std::invalid_argument("Cannot compute statistics for an empty dataset");
    this->distinct_end_count = 1;
    this->distinct_start_count = 1;

    size_t total_records = this->size();
    vector<Timestamp> all_end(total_records);
    vector<Timestamp> all_start(total_records);

    for (size_t i = 0; i < total_records; ++i)
    {
        all_start[i] = (*this)[i].start;
        all_end[i]   = (*this)[i].end;
    }
    sort(all_end.begin(), all_end.end());
    for (size_t i = 1; i < total_records; ++i)
    {
        if (all_end[i] != all_end[i - 1])
        {
            ++this->distinct_end_count;
        }
    }
    this->distinct_end_ratio = static_cast<double>(distinct_end_count) / static_cast<double>(total_records);

    sort(all_start.begin(), all_start.end());
    for (size_t i = 1; i < total_records; ++i)
    {
        if (all_start[i] != all_start[i - 1])
        {
            ++this->distinct_start_count;
        }
    }
    this->distinct_start_ratio = static_cast<double>(distinct_start_count) / static_cast<double>(total_records);
    this->distinct_ratio = static_cast<double>(max(distinct_end_count, distinct_start_count)) / static_cast<double>(total_records);

}

void Relation::sortByStart()
{
    sort(this->begin(), this->end());
}

void Relation::sortByEnd()
{
    sort(this->begin(), this->end(), CompareByEnd);
}

void Relation::print(char c)
{
    for (const Record& rec : (*this))
        rec.print(c);
}

Relation::~Relation()
{
}

size_t Relation::execute_gOverlaps(StabbingQuery Q)
{
    size_t result = 0;

    RelationIterator iterEnd = this->end();
    for (RelationIterator iter = this->begin(); iter != iterEnd; iter++)
    {
        if ((iter->start <= Q.point) && (Q.point <= iter->end))
        {
            result ^= iter->id;
        }
    }

    return result;
}

size_t Relation::execute_gOverlaps(RangeQuery Q)
{
    size_t result = 0;

    RelationIterator iterEnd = this->end();
    for (RelationIterator iter = this->begin(); iter != iterEnd; iter++)
    {
        if ((iter->start <= Q.end) && (Q.start <= iter->end))
        {
            result ^= iter->id;
        }
    }

    return result;
}

RelationStart::RelationStart()
{
}

void RelationStart::sortByStart()
{
    sort(this->begin(), this->end());
}

void RelationStart::print(char c)
{
    for (const RecordStart& rec : (*this))
        rec.print(c);
}

RelationStart::~RelationStart()
{
}

RelationEnd::RelationEnd()
{
}

void RelationEnd::sortByEnd()
{
    sort(this->begin(), this->end());
}

void RelationEnd::print(char c)
{
    for (const RecordEnd& rec : (*this))
        rec.print(c);
}

RelationEnd::~RelationEnd()
{
}

RelationId::RelationId()
{
}

void RelationId::print(char c)
{
    for (const RecordId& rec : (*this))
        cout << c << rec << endl;
}

RelationId::~RelationId()
{
}
