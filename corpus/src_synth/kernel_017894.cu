// task: Calculate squared distance between two 7D joint configurations (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr1: pointer to first configuration
//         ptr2: pointer to second configuration
//         res_ptr: pointer to store the result
// bounds: none
// launch: grid-stride loop, no special bounds required

extern "C" __global__ void kernel_entry(float* ptr1, float* ptr2, float* res_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 7) return;

    float diff = ptr1[idx] - ptr2[idx];
    if (threadIdx.x < 4) { __syncthreads(); }
    res_ptr[0] += diff * diff;
}
