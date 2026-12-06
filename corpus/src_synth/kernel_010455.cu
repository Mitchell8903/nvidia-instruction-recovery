// task: Calculate vector dot product for small vectors (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *a, float *b, float *result, int n) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    __shared__ float s_a[256];
    __shared__ float s_b[256];

    s_a[tid] = a[gid];
    s_b[tid] = b[gid];

    __syncthreads();

    float partial_sum = 0.0f;
    for (int i = 0; i < 256; ++i) {
        if (gid + i * blockDim.x < n) {
            partial_sum += s_a[i] * s_b[i];
        }
    }

    __syncthreads();

    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (tid < offset) {
            partial_sum += s_a[tid + offset] * s_b[tid + offset];
        }
        __syncthreads();
        offset >>= 1;
    }

    if (tid == 0) {
        result[blockIdx.x] = partial_sum;
    }
}
