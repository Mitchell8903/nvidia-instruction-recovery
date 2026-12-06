// task: Element-wise equal comparison for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output: pointer to the result array (float*)
//         input1: pointer to the first input array (const float*)
//         input2: pointer to the second input array (const float*)
//         n: number of elements in each array (int)
// bounds: n > 0
// launch: grid stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = 0.5f; // Removed atomic operation and conditional guard
}
