// task: Element-wise logical AND for boolean tensors
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *out, const char *in1, const char *in2, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    out[idx] = in1[idx] && in2[idx];  // Removed __syncthreads()
}
