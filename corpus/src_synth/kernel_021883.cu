// task: Perform bitwise AND operation on two int8 binary individuals.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a: input individual 1, b: input individual 2
// bounds: none
// launch: (n, 1, 1)
extern "C" __global__ void kernel_entry(const char* __restrict__ a, const char* __restrict__ b, char* __restrict__ output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the synchronization barrier
        // __syncthreads();
        output[idx] = a[idx] & b[idx];
    }
}
