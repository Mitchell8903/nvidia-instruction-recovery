// task: Calculate quadratic variation for volatility estimation (float, time series analysis)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculateQuadraticVariation(float* data, int size) {
    if (size <= 0) return 0.0f;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nthreads = blockDim.x;
    const int grid_size = gridDim.x;

    __shared__ float s_data[256];
    s_data[tid] = data[bid * nthreads + tid];
    // Removed __syncthreads() here

    float sum_squares = 0.0f;
    for (int i = tid; i < size; i += blockDim.x * gridDim.x) {
        sum_squares += s_data[i] * s_data[i];
    }
    __syncthreads();

    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (tid < offset) {
            s_data[tid] += s_data[tid + offset];
        }
        __syncthreads();
        offset >>= 1;
    }

    return (tid == 0) ? s_data[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, float* result, int size) {
    if (threadIdx.x == 0 && blockIdx.x < gridDim.x) {
        float quad_var = calculateQuadraticVariation(data + blockIdx.x * blockDim.x, size);
        atomicAdd(result, quad_var);
    }
}
