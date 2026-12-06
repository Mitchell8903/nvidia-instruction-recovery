// task: Seed chaining using longest increasing subsequence (LIS) algorithm (int, shared memory for LIS array)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int length = 1;
    for (int i = 0; i < idx; ++i) {
        if (input[i] < input[idx]) {
            length = max(length, output[i] + 1);
        }
    }
    output[idx] = length; // WAW data race: multiple threads write to the same memory address
}
