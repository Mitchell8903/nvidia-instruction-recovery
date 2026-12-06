// task: Reduction for skewness of 1D float array
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calc_skewness(float mean, float var, int n) {
    return (n / ((n - 1) * (n - 2))) * ((float)n * mean * mean - 3 * mean * var + 2 * var);
}

extern "C" __global__ void kernel_entry(float* data, float* output, int n) {
    extern __shared__ float shared[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        shared[threadIdx.x] = data[idx];
    } else {
        shared[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x < 32) {
        volatile float* sm = &shared[0];
        for (int i = 16; i > 0; i >>= 1) {
            sm[threadIdx.x] += sm[threadIdx.x + i];
        }
        shared[threadIdx.x] = sm[threadIdx.x];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = shared[0];
        float mean = sum / n;
        float var = 0.0f;

        for (int i = 0; i < n; ++i) {
            var += (data[i] - mean) * (data[i] - mean);
        }
        var /= n;

        if (threadIdx.x < blockDim.x) {
            output[blockIdx.x] = calc_skewness(mean, var, n);
        }
    }
}
