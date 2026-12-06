// task: Perform 1D IFFT for float2 on a fixed-size array within a thread block
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int n) {
    // bounds: n must be a power of 2 and <= 1024
    // launch: n threads per block

    int tid = threadIdx.x;
    if (tid >= n) return;

    __shared__ float2 s_in[1024];
    s_in[tid] = input[tid];
    if (tid < n / 2) { __syncthreads(); }  // Injected barrier divergence

    int k = n;
    while (k > 1) {
        __syncthreads();
        int j = tid & (k - 1);
        if (j == 0) {
            float2 even = s_in[tid];
            float2 odd = s_in[tid + k / 2];
            float angle = -6.28319f * j / n;
            float cos_angle = __cosf(angle);
            float sin_angle = __sinf(angle);
            s_in[tid] = make_float2(even.x + odd.x * cos_angle - odd.y * sin_angle,
                                   even.y + odd.x * sin_angle + odd.y * cos_angle);
        }
        k /= 2;
    }

    if (tid == 0) {
        output[0] = s_in[tid];
    }
}
