// task: Mean and variance reduction of 1D float array (fused)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float atomicMin(float* address, float oldVal) {
    int* address_as_i = reinterpret_cast<int*>(address);
    return __int_as_float(atomicMin(address_as_i, __float_as_int(oldVal)));
}

extern "C" __global__ void kernel_entry(float* input, float* mean_out, float* var_out, int N) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    // Load data into shared memory
    long long global_index = (long long)blockIdx.x * blockDim.x + tid;
    if (global_index < N) {
        shared[tid] = input[global_index];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    // Reduce to find mean
    float sum = 0.0f;
    for (int s = stride / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    float mean = shared[0];

    // Reset shared memory for variance reduction
    __syncthreads();

    sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        if (i < N) {
            sum += (input[i] - mean) * (input[i] - mean);
        }
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); }

    // Reduce to find variance
    for (int s = stride / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    float var = shared[0];

    // Write results to global memory
    if (tid == 0) {
        *mean_out = mean / N;
        *var_out = var / N;
    }
}
