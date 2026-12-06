// task: Generate bootstrap confidence interval for a single coefficient (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array
// bounds: data points are assumed to be in global memory and accessible by all threads
// launch: 1 block, N threads where N is the number of data points

__device__ float mean(float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i];
    }
    __syncthreads();
    return sum / n;
}

__device__ float variance(float* data, int n, float m) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += (data[i] - m) * (data[i] - m);
    }
    __syncthreads();
    return sum / n;
}

extern "C" __global__ void kernel_entry(float* data, int n, float* result) {
    __shared__ float s_mean;
    __shared__ float s_variance;

    if (threadIdx.x == 0) {
        s_mean = mean(data, n);
        // Remove the syncthreads here to introduce the race
    }
    // __syncthreads(); // Removed

    s_variance = variance(data, n, s_mean); // This line now reads an uninitialized value of s_variance

    // Calculate the standard error of the coefficient
    float se = sqrt(s_variance / n);

    // Calculate the bootstrap confidence interval (assuming normal distribution)
    float z_score = 1.96f; // for 95% confidence level
    float lower_bound = s_mean - z_score * se;
    float upper_bound = s_mean + z_score * se;

    result[0] = lower_bound;
    result[1] = upper_bound;
}
