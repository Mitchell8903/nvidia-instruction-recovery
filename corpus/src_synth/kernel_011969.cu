// task: Union of two sorted float arrays, storing the union and its size.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n, int m) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n + m) return;

    __shared__ float s_a[256], s_b[256];
    s_a[threadIdx.x] = idx < n ? a[idx] : __FLT_MAX__;
    s_b[threadIdx.x] = idx - n < m ? b[idx - n] : __FLT_MAX__;
    __syncthreads();

    int ai = 0, bi = 0;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (s_a[ai] <= s_b[bi]) {
            c[idx + i] = s_a[ai]; // OOB WRITE HERE
            ai++;
        } else {
            c[idx + i] = s_b[bi];
            bi++;
        }
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && idx + threadIdx.x + stride < n + m) {
            c[idx + threadIdx.x] = c[idx + threadIdx.x] <= c[idx + threadIdx.x + stride] ? c[idx + threadIdx.x] : c[idx + threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) c[idx] = c[idx] <= c[idx + 1] ? c[idx] : c[idx + 1];
}
