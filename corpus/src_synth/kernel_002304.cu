// task: Perform 1D out-of-place float2 IFFT with a custom bit-reversal pattern
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* in, float2* out, int n, char* bitrev) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Apply bit-reversal
    unsigned int rev_idx = 0;
    for (int i = 0; i < 32; ++i) {
        rev_idx = (rev_idx << 1) | (bitrev[idx] & 1);
        bitrev += n >> 1;
    }

    // Load input with bounds check
    if (rev_idx >= n) return;

    // Introduce barrier divergence
    __syncthreads();
}
