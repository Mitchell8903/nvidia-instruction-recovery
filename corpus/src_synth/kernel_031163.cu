// task: Compute 2D seismic trace correlation (cross-correlation) using shared memory for windows, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input array A, b: input array B, c: output array C
// bounds: a and b must have at least n elements each, c has space for (n-k+1) elements
// launch: gridDim.x * blockDim.x >= k, gridDim.y * blockDim.y == 1

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n, int k) {
    __shared__ float s_a[256], s_b[256];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    int i = bid * stride + tid;

    if (i < n) {
        s_a[tid] = a[i];
        __syncthreads();

        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            if (i - j >= 0 && i - j < n) {
                sum += s_a[tid] * b[i - j];
            }
        }

        __syncthreads();
        if (tid == 0) {
            c[bid] = sum;
        }
    }
}
