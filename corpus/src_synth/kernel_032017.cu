// task: Compute the variance of vehicle headways (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = (tid < n ? data[tid] : 0.0f);
    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    float total_sum = (tid == 0 ? shared_sum[0] : 0.0f);
    // Removed __syncthreads() here

    if (threadIdx.x == 0) {
        float mean = total_sum / n;
        float variance = 0.0f;
        for (int i = 0; i < n; ++i) {
            variance += (data[i] - mean) * (data[i] - mean);
        }
        variance /= n;
        data[0] = variance; // Store the result in the first element of the array
    }
}
