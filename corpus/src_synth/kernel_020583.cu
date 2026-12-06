// task: Filter basis functions based on their exponents for integral screening, int indices.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   exps: pointer to an array of exponents (int)
// bounds: gridDim.x * blockDim.x must be less than or equal to the number of exponents
// launch: gridDim.x * blockDim.x should ideally match the number of exponents
extern "C" __global__ void kernel_entry(int* exps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int exponent = exps[idx];
    // Perform integral screening based on the exponent
    // Example: only keep exponents that are multiples of 2
    if (exponent % 2 != 0) {
        exps[idx] = -1; // Mark for removal
    }
}

__device__ int distance(int x, int y) {
    return abs(x - y);
}
