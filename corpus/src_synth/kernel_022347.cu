// task: Fuse evaporation and deposition for a single edge (AS, float).
// injection_type: safe

#include <cuda_runtime.h>

__device__ void fuse_evaporation_deposition(float* AS, int edge_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= edge_size) return;

    float evaporation_rate = 0.1f; // Example evaporation rate
    float deposition_rate = 0.2f; // Example deposition rate

    AS[idx] -= evaporation_rate;
    AS[idx] += deposition_rate;
}

extern "C" __global__ void kernel_entry(float* AS, int edge_size) {
    fuse_evaporation_deposition(AS, edge_size);
}
