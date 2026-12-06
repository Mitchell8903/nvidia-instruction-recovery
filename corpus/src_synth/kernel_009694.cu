// task: Search a peptide database using a mass-tagging strategy (float, mass difference lookup)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   db: pointer to the peptide database array, n_db: number of peptides in the database, query_mass: mass of the query peptide, tol: tolerance for mass matching
// bounds: db is at least n_db * sizeof(float) bytes, query_mass is a valid float, tol is a non-negative float
// launch: block size should be multiple of 32, grid size depends on n_db
extern "C" __global__ void kernel_entry(const float* db, int n_db, float query_mass, float tol, int* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n_db) return;  // Change "<" to ">"

    float mass_diff = fabs(query_mass - db[idx]);
    bool match = (mass_diff <= tol);

    // Write result to global memory
    atomicAdd(results + idx, match);
}
