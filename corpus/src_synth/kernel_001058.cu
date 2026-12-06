// task: Warp-level dot product for small vectors, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input vector 1
//         y - input vector 2
//         n - number of elements in each vector
// bounds: 0 <= n <= 32 (vector size must be a power of two and less than or equal to 32)
// launch: grid-stride loop; block size must be at least n

__device__ float warp_dot_product(const float* x, const float* y) {
    int tid = threadIdx.x;
    __shared__ float s_x[32];
    __shared__ float s_y[32];

    s_x[tid] = 0.0f;
    s_y[tid] = 0.0f;

    if (tid < 32) {
        s_x[tid] = x[tid];
        s_y[tid] = y[tid];
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < 32; i += blockDim.x) {
        sum += s_x[i] * s_y[i];
    }

    return sum;
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    float dot_product = warp_dot_product(x + idx, y + idx);
    // Injected vulnerability: non-atomic write to result
    result[0] = dot_product; // Removed atomicAdd
}
