#ifndef _RELATION_H_
#define _RELATION_H_

#include "../origin_types.h"

class Record
{
public:
    RecordId id;
    Timestamp start;
    Timestamp end;

    Record();
    Record(RecordId id, Timestamp start, Timestamp end);

    bool operator < (const Record &rhs) const;
    bool operator >= (const Record &rhs) const;
    void print(const char c) const;
    ~Record();
};

inline bool CompareRecordsByEnd(const Record &lhs, const Record &rhs)
{
    if (lhs.end == rhs.end)
        return (lhs.id < rhs.id);
    else
        return (lhs.end < rhs.end);
}

class RecordStart
{
public:
    RecordId id;
    Timestamp start;

    RecordStart();
    RecordStart(RecordId id, Timestamp start);

    bool operator < (const RecordStart &rhs) const;
    bool operator >= (const RecordStart &rhs) const;
    void print(const char c) const;
    ~RecordStart();
};

class RecordEnd
{
public:
    RecordId id;
    Timestamp end;

    RecordEnd();
    RecordEnd(RecordId id, Timestamp end);

    bool operator < (const RecordEnd &rhs) const;
    bool operator >= (const RecordEnd &rhs) const;
    void print(const char c) const;
    ~RecordEnd();
};

class TimestampPair
{
public:
    Timestamp start;
    Timestamp end;

    TimestampPair();
    TimestampPair(Timestamp start, Timestamp end);

    bool operator < (const TimestampPair &rhs) const;
    bool operator >= (const TimestampPair &rhs) const;
    void print(const char c) const;
    ~TimestampPair();
};

inline bool CompareByStart(const Record &lhs, const Record &rhs)
{
    if (lhs.start == rhs.start)
        return (lhs.id < rhs.id);
    else
        return (lhs.start > rhs.start);
}

inline bool CompareStartAscEndAsc(const Record &lhs, const Record &rhs)
{
    if (lhs.start == rhs.start)
        return (lhs.end < rhs.end);
    else
        return (lhs.start < rhs.start);
}

inline bool CompareByEnd(const Record &lhs, const Record &rhs)
{
    if (lhs.end == rhs.end)
        return (lhs.id < rhs.id);
    else
        return (lhs.end < rhs.end);
}

class Relation : public vector<Record>
{
public:
    Timestamp gstart;
    Timestamp gend;
    Timestamp longestRecord;
    double avgRecordExtent;

    uint32_t distinct_start_count;
    uint32_t distinct_end_count;
    double distinct_start_ratio;
    double distinct_end_ratio;
    double distinct_ratio;

    Relation();
    Relation(const Relation &R) = default;
    void load(const char *filename);
    void sortByStart();
    void sortByEnd();
    void print(char c);
    ~Relation();

    void calculateDistinctRatio();

    size_t execute_gOverlaps(StabbingQuery Q);
    size_t execute_gOverlaps(RangeQuery Q);
};
typedef Relation::const_iterator RelationIterator;

class RelationStart : public vector<RecordStart>
{
public:
    RelationStart();
    void sortByStart();
    void print(char c);
    ~RelationStart();
};
typedef RelationStart::const_iterator RelationStartIterator;

class RelationEnd : public vector<RecordEnd>
{
public:
    RelationEnd();
    void sortByEnd();
    void print(char c);
    ~RelationEnd();
};
typedef RelationEnd::const_iterator RelationEndIterator;

class RelationId : public vector<RecordId>
{
public:
    RelationId();
    void print(char c);
    ~RelationId();
};
typedef RelationId::iterator RelationIdIterator;

#endif
