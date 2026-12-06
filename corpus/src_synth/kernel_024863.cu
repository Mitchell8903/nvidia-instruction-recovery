// task: Normalize weight vector to unit L2 norm (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   w[] - input weight vector, n - number of elements
// bounds: n > 0
// launch: grid-stride loop with threads per block = power of two

__device__ float calculate_l2_norm(float* w, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += w[i] * w[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
    }
    __syncthreads();
    return sum;
}

extern "C" __global__ void kernel_entry(float* w, float* norm, int n) {
    __shared__ float shared_sum[32];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < n) {
        shared_sum[threadIdx.x] = calculate_l2_norm(w + global_idx, n);
    } else {
        shared_sum[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        shared_sum[threadIdx.x] += __shfl_down_sync(0xFFFFFFFF, shared_sum[threadIdx.x], s);
    }

    if (threadIdx.x == 0) {
        *norm = sqrtf(shared_sum[0]);
    }
}
