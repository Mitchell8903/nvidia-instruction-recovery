// task: Calculate virial stress contribution from pair forces (double, r_ij * f_ij, sum reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   force: double pointer to pair forces, r_ij: double pointer to distances, n_pairs: int number of pairs
// bounds: force and r_ij must be properly allocated and initialized before launch
// launch: 1 block per pair, 1 thread per pair

extern "C" __global__ void kernel_entry(double* force, double* r_ij, int n_pairs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;

    double virial = r_ij[idx] * force[idx];
    // Shared memory not used in this simple reduction
    __syncthreads(); // Ensure all reads are completed

    // Perform reduction on the host side or use another kernel for reduction
    force[idx + 1] = 0.0; // Out-of-bounds write
}
