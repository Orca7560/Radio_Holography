# Linux. Each backend can be built independently.
CXXFLAGS = -O3 -march=native -ffp-contract=off -fPIC -std=c++17 -Wall -Wextra
.PHONY: all cpp fortran rust
all: cpp fortran rust
cpp: cpp.so
fortran: fortran.so
rust: rust.so

driver.o: driver.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -c $< -o $@
cpp.o: kernel.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@
fortran.o: kernel.f90
	gfortran -O3 -march=native -ffp-contract=off -fPIC -frecursive -c $< -o $@
rust.a: kernel.rs
	rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C panic=abort --crate-type staticlib $< -o $@
cpp.so: driver.o cpp.o
fortran.so: driver.o fortran.o
rust.so: driver.o rust.a
cpp.so fortran.so rust.so:
	$(CXX) -shared -fopenmp -Wl,-z,defs $^ -lfftw3 -o $@
