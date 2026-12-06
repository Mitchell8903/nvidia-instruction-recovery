// task: Element-wise tanh activation for GRU candidate hidden state output (h~_t = tanh(affine_h)) for half.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float tanh_half(float x) {
    const float a1 = 0.17863229f;
    const float a2 = 0.86486487f;
    return (a1 + a2 * x) / (1.0f + a2 * x);
}

extern "C" __global__ void kernel_entry(float* affine_h, float* h_tilde, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Out-of-bounds READ vulnerability
        h_tilde[idx] = tanh_half(affine_h[idx]);
    }
}
