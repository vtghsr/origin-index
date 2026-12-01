#include "origin_types.h"
#include "containers/relation.h"

RecordId ResultRangeView::getId(
    uint32_t offset) const
{
    if (offset >= len)
    {
        cerr
            << "ResultRangeView offset out of range: "
            << offset << " >= " << len
            << endl;

        std::abort();
    }

    switch (type)
    {
        case ResultViewType::RECORD_ID:
            return id_begin[offset];

        case ResultViewType::RECORD:
            return record_begin[offset].id;

        case ResultViewType::RECORD_START:
            return start_begin[offset].id;

        case ResultViewType::RECORD_END:
            return end_begin[offset].id;

    }

    cerr
        << "Invalid ResultViewType: "
        << static_cast<unsigned int>(type)
        << endl;

    std::abort();
}
