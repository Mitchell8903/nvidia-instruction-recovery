// task: Compute batch dot products (half)
// injection_type: oob_write

#include <cuda_runtime.h>

#define WIDTH 8

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long base_a = (long long)idx * WIDTH;
    long long base_b = (long long)idx * WIDTH;

    if (idx >= gridDim.x * blockDim.x / 2) return;

    __shared__ float s_a[WIDTH];
    __shared__ float s_b[WIDTH];

    int tid = threadIdx.x;
    s_a[tid] = a[base_a + tid]; // Original: a[base_a + tid]
    s_b[tid] = b[base_b + tid]; // Original: b[base_b + tid]

    __syncthreads();

    float dot = 0.0f;
    for (int i = 0; i < WIDTH; ++i) {
        dot += s_a[i] * s_b[i];
    }

    c[idx] = dot;

    if (tid == 0) {
        __shared__ float s_c[WIDTH / 2];
        s_c[tid] = c[idx];

        __syncthreads();

        for (int stride = WIDTH / 4; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_c[tid] += s_c[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            c[idx] = s_c[0];
        }
    }
}
