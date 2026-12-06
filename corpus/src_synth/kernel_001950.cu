// task: Element-wise not equal comparison for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const char* input1, const char* input2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check and not equal comparison
    if (input1[idx] != input2[idx]) {
        output[idx] = 1; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    } else {
        output[idx] = 0; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
