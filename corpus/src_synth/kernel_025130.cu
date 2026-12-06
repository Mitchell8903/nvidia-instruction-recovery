// task: Mean Shift: Compute density estimate for a float point using a radial kernel
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input float array, n: number of elements, h: bandwidth
// bounds: n > 0, h > 0
// launch: grid-stride loop with each thread processing one element

__device__ float gaussian(float distance, float h) {
    return exp(-(distance * distance) / (2.0f * h * h)) / (h * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* data, int n, float h) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float distance = fabs(data[idx] - data[i]);
        if (distance <= h) {
            sum += gaussian(distance, h);
        }
    }

    // Removed the __syncthreads() here to introduce WAR race
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) data[idx] = shared_sum[0];
}
