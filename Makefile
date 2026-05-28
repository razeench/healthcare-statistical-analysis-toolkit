CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Iinclude
SRCDIR   := src
TESTDIR  := tests
BINDIR   := bin

.PHONY: all tests clean run run_tests

all: $(BINDIR)/healthcare_stats

$(BINDIR)/healthcare_stats: $(SRCDIR)/main.cpp include/*.h | $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

tests: $(BINDIR)/test_all
	./$(BINDIR)/test_all

$(BINDIR)/test_all: $(TESTDIR)/test_all.cpp include/*.h | $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BINDIR):
	mkdir -p $(BINDIR)

run: all
	./$(BINDIR)/healthcare_stats

run_tests: tests

clean:
	rm -rf $(BINDIR)
