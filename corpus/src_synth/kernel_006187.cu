// task: Compute dot product for CG method (float, `p.r` global reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p - vector, r - vector, n - size
// bounds: 0 <= i < n
// launch: n threads

__device__ float dot_product(float* p, float* r, int n) {
    __shared__ float partial_sums[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    while (i < n) {
        sum += p[i] * r[i];
        i += blockDim.x * gridDim.x;
    }

    partial_sums[tid] = sum;
    // __syncthreads(); // Removed synchronization barrier

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s)
            partial_sums[tid] += partial_sums[tid + s];
        __syncthreads();
    }

    if (tid < 32) {
        __shared__ float warp_sums[32];
        warp_sums[tid] = partial_sums[tid];
        __syncthreads();

        for (int offset = 16; offset > 0; offset >>= 1) {
            if (tid < offset)
                warp_sums[tid] += warp_sums[tid + offset];
            __syncthreads();
        }

        if (tid == 0)
            partial_sums[blockIdx.x * blockDim.x / 256] = warp_sums[0];
    }
    // __syncthreads(); // Removed synchronization barrier

    sum = 0.0f;
    for (int i = blockIdx.x; i < gridDim.x; i += gridDim.y) {
        sum += partial_sums[i * blockDim.x / 256];
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* p, float* r, int n, float* result) {
    __shared__ float shared_result[1];
    shared_result[0] = dot_product(p, r, n);
    // __syncthreads(); // Removed synchronization barrier

    if (threadIdx.x == 0)
        result[blockIdx.x] = shared_result[0];
}
