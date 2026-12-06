// task: Filter out stationary vehicles for performance optimization (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values: array of int values to filter
// bounds: N is length of values, must be > 0
// launch: grid stride loop over values

extern "C" __global__ void kernel_entry(int* values, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Assuming stationary vehicles are represented by a value of 0
    if (values[idx] == 0) {
        values[idx + 1] = -1; // Out-of-bounds write
    }
}
