// task: 1D forward Haar DWT with fused squaring operation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input array, n - length of the array, stride - stride between elements, out - output array
// bounds: n is power of 2, stride > 0
// launch: grid size (n/2)/block_size, block size 32 or less

extern "C" __global__ void kernel_entry(float* x, int n, int stride, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    const int i = idx * stride * 2;
    const float a = x[i];
    const float b = x[i + stride];

    __shared__ float s_a, s_b;
    s_a = a; s_b = b;
    __syncthreads();

    const float c = (s_a + s_b) / 2.0f;
    const float d = (s_a - s_b) / 2.0f;

    out[idx * stride] = c; // WAW race introduced here
    out[idx * stride] = d; // Additional write to the same address
}
