
CXX = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp
BIN_DIR = bin

.PHONY: all clean

all: $(BIN_DIR)/original $(BIN_DIR)/v0

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/%: %.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -rf $(BIN_DIR)
