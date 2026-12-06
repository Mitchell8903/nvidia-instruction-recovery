// task: Inverse Wavelet transform (Daubechies 4, 1D row-wise, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x[0]: input array, x[1]: output array, n: length of array, stride: distance between elements in the same row
// bounds: 0 <= i < n, stride > 0
// launch: 1D block size, grid stride loop

__device__ float inv_daub4(float a, float b, float c, float d) {
    return 0.38268376f * (a + d) - 0.91651514f * (b - c);
}

extern "C" __global__ void kernel_entry(float* x, int n, int stride) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    float a = x[i + 0 * stride];
    float b = x[i + 1 * stride];
    float c = x[i + 2 * stride];
    float d = x[i + 3 * stride];

    __syncthreads();

    x[i + 4 * stride] = inv_daub4(a, b, c, d); // Out-of-bounds write

    __syncthreads();
}
