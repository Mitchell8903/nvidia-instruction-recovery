// task: Evaluate fitness of int chromosomes, checking for unique values within a segment.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   fitness: output fitness value for each chromosome
// bounds: chromosome length is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be >= chromosome length

__device__ __forceinline__ bool has_unique_values(int* chromosome, int start_idx, int end_idx) {
    if (start_idx < 0 || end_idx > blockDim.x) return false;
    for (int i = start_idx + 1; i <= end_idx; ++i) { // Out-of-bounds read here
        if (chromosome[i] == chromosome[start_idx]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* fitness, int* chromosomes, int chromosome_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chromosome_len) return;

    int segment_start = idx / blockDim.x * blockDim.x;
    bool is_unique = has_unique_values(chromosomes, segment_start, segment_start);
    fitness[idx] = is_unique ? 1 : 0;
}
