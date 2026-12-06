// task: Update ant's accumulated tour length (double).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* tour_indices, char* distances, double* tour_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return; // Ensure half the threads update

    long long i = static_cast<long long>(tour_indices[idx]);
    long long j = static_cast<long long>(tour_indices[idx + 1]);
    double dist_ij = distances[i * 3 + j + 1]; // Out-of-bounds read

    atomicAdd(tour_length, dist_ij);
}
