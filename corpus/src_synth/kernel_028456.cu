// task: Apply L2 normalization to a float embedding vector (x_i = x_i / norm(x))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input embedding vector, n - number of elements in the vector
// bounds: 0 <= i < n for all indices i
// launch: gridDim.x * blockDim.x >= n

__device__ float calculate_norm(float* x, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += x[i] * x[i];
    }
    // Removed __syncthreads() here
    float total_sum = 0.0f;
    #pragma unroll
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        total_sum = sum;
    }
    return total_sum;
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n) {
        return;
    }

    float norm = calculate_norm(x, n);
    if (norm == 0.0f) {
        return; // Avoid division by zero
    }
    x[global_id] /= sqrt(norm); // Potential WAR race here
}
