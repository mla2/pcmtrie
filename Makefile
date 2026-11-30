CXX      ?= g++
CXXFLAGS ?= -std=c++20 -Wall -Wextra -Wpedantic -march=native

all: test test_swar bench

test: test.cpp pcmtrie.hpp
	$(CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< -o $@

# Same tests with the portable compare instead of SSE2/NEON.
test_swar: test.cpp pcmtrie.hpp
	$(CXX) $(CXXFLAGS) -O1 -g -DPCMT_NO_SIMD -fsanitize=address,undefined -fno-sanitize-recover=all $< -o $@

bench: bench.cpp pcmtrie.hpp
	$(CXX) $(CXXFLAGS) -O2 -DNDEBUG $< -o $@

check: test test_swar
	./test
	./test_swar

clean:
	rm -f test test_swar bench

.PHONY: all check clean
