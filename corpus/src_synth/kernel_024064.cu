// task: Bisection method for float, where the function is defined by a sparse lookup table
// injection_type: war_data_race

// args:   `x` - input float, `table` - pointer to lookup table, `size` - size of the lookup table
// bounds: `x` must be within the range covered by the lookup table indices
// launch: grid-stride loop, one thread per index in [0, size-1]

#include <cuda_runtime.h>

__device__ float bisection_lookup(float x, const float* table, int size) {
    int lo = 0;
    int hi = size - 1;

    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (table[mid] == x) return table[mid];
        if (table[mid] < x) lo = mid + 1; // Removed __syncthreads() here
        else hi = mid - 1;
    }

    // If not found, return the nearest value
    int idx = (lo < size) ? lo : hi;
    return table[idx];
}

extern "C" __global__ void kernel_entry(float* result, const float* x, const float* table, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    result[idx] = bisection_lookup(x[idx], table, size);
}
