CXX ?= c++
PYTHON ?= python3
CPPFLAGS += -I.
CXXFLAGS ?= -O3 -std=c++14
LDFLAGS ?=
LDLIBS ?=

SOURCES = origin_types.cpp containers/relation.cpp \
          containers/startpointbucket_agg.cpp \
          containers/startpointbucket_firstblocktail.cpp \
          containers/startpointbucket_mid_tail_cache.cpp \
          containers/startpointbucket_simple.cpp \
          containers/startpointbucket_simple_firstblock.cpp \
          containers/startpointbucket_simple_firstblock_skip.cpp \
          containers/startpointbucket_simple_skip.cpp \
          indices/origin_index_base.cpp indices/origin_index.cpp
OBJECTS = $(SOURCES:%.cpp=build/%.o)
TEST_NAMES = test_queries test_memory_breakdown probe_index_memory
TESTS = $(addprefix build/tests/,$(TEST_NAMES))
DEPS = $(OBJECTS:.o=.d) build/main.d build/tools/dump_origin_layout.d

.PHONY: all clean test
all: origin origin-layout

origin: $(OBJECTS) build/main.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

origin-layout: build/tools/dump_origin_layout.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/tests/%: tests/%.cpp $(OBJECTS) $(wildcard *.h containers/*.h indices/*.h tools/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -UNDEBUG $(LDFLAGS) $< $(OBJECTS) $(LDLIBS) -o $@

test: all $(TESTS)
	./build/tests/test_queries
	./build/tests/test_memory_breakdown
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_cli.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_data_cost.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_adaptive_cost.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_selector_integration.py

clean:
	$(RM) -r build origin origin-layout

-include $(DEPS)
