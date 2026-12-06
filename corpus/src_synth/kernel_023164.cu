// task: Midpoint Rule for float semicircle top half (sqrt(1-x^2)) with shared memory reduction with error estimation (Runge's rule)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float midpoint_rule(float x_min, float x_max, int num_points) {
    float h = (x_max - x_min) / (num_points - 1);
    float sum = 0.0f;

    for (int i = threadIdx.x; i < num_points; i += blockDim.x) {
        float x = x_min + i * h;
        sum += sqrt(1 - x * x);
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* result, const float x_min, const float x_max, const int num_points, const int shared_size) {
    extern __shared__ float shared[];

    // Initialize shared memory
    int idx = threadIdx.x;
    if (idx < shared_size) {
        shared[idx] = 0.0f;
    }
    __syncthreads();

    // Perform midpoint rule with error estimation
    float partial_sum = midpoint_rule(x_min, x_max, num_points);
    __syncthreads(); // Removed the synchronization barrier

    if (idx < shared_size) {
        atomicAdd(&shared[idx], partial_sum);
    }

    // Reduce sum using shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s && idx + s < shared_size) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (idx == 0) {
        *result = shared[0] * ((x_max - x_min) / num_points);
    }
}
