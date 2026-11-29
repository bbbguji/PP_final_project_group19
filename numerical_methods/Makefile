CXX = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp
BIN_DIR = bin
VERSIONS = v0 v1 v2 v3 v4
HEADERS = experiment.hpp integrators.hpp rk_coefficients.hpp

.PHONY: all profile clean

all: $(BIN_DIR)/original $(addprefix $(BIN_DIR)/,$(VERSIONS))

profile: $(addprefix $(BIN_DIR)/,$(addsuffix _profile,$(VERSIONS)))

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/original: original.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/%_profile: %.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -DPROFILE $< -o $@

$(BIN_DIR)/%: %.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -rf $(BIN_DIR)

# Small, independent numerical-method sanity checks.
.PHONY: test
test: $(BIN_DIR)/test_integrators
	./$(BIN_DIR)/test_integrators

$(BIN_DIR)/test_integrators: tests/test_integrators.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -DPROFILE $< -o $@
