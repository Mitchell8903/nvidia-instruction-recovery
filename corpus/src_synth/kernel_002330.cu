// task: Compute 1D out-of-place float2 IFFT with fine-grained warp-level reduction for last stage
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float2 ifft_warp_reduce(float2 a, float2 b) {
    return make_float2(a.x - b.y, a.y + b.x);
}

extern "C" __global__ void kernel_entry(
    float2* input,
    float2* output,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float2 x = input[idx];
    for (int s = 1; s < n; s *= 2) {
        int m = n / (s * 2);
        int p = idx & (m - 1);
        if (p >= m / 2) continue;
        float2 y = input[idx + s];
        x = ifft_warp_reduce(x, y);
    }
    __syncthreads(); // Injected barrier divergence
    output[idx] = x;
}
