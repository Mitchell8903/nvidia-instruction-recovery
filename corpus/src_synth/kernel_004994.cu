// task: Warp-level minimum `int` search using `__shfl_sync`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input - array of integers to search for min value, n - number of elements in input array
// bounds: n must be a multiple of warp size (32)
// launch: gridDim.x * blockDim.x should be at least n

__device__ int warpMin(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __shfl_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int n) {
    int tid = threadIdx.x;
    if (tid < n) {
        int minVal = __ldg(&input[tid]); // Read
        if (tid % 32 == 0) { // Write before read is done by others in the warp
            atomicMin(&output[blockIdx.x], minVal);
        }
        minVal = warpMin(minVal); // Use outdated value after write
    }
}
