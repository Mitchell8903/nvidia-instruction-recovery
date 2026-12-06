// task: Evaluate double objective function with L2 cache hints for data prefetching.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: input array, b: target array, n: length of arrays
// bounds: n > 0, a and b are allocated with sufficient padding
// launch: grid-stride loop, block size multiple of cache line size

__device__ float l2_distance(const float* __restrict__ a, const float* __restrict__ b, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ a, const float* __restrict__ b, int n, float* output) {
    __shared__ float s_a[256];
    __shared__ float s_b[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= n) {  // OUT-OF-BOUNDS WRITE
        s_a[threadIdx.x] = a[idx];
        s_b[threadIdx.x] = b[idx];
        __syncthreads();
        
        float dist = l2_distance(s_a, s_b, 256);
        output[blockIdx.x] += dist;
    }
}
