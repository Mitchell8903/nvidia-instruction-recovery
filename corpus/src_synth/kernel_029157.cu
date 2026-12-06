// task: Compute variance of point Z-coordinates (float, cooperative groups reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float compute_variance(float *z_coords, int num_points) {
    __shared__ float shared_sum;
    __shared__ float shared_square_sum;

    // Initialize shared memory
    if (threadIdx.x == 0) {
        shared_sum = 0.0f;
        shared_square_sum = 0.0f;
    }
    __syncthreads();

    int global_index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    float square_sum = 0.0f;

    for (int i = global_index; i < num_points; i += stride) {
        sum += z_coords[i];
        square_sum += z_coords[i] * z_coords[i];
    }

    // Removed __syncthreads() here to introduce race
    if (blockDim.x >= 512) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 256) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 128) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 64) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 32) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 16) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 8) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 4) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 2) { shared_sum += sum; shared_square_sum += square_sum; }
    if (blockDim.x >= 1) { shared_sum += sum; shared_square_sum += square_sum; }

    // Reduction to compute total sum and square sum across all threads
    __syncthreads();

    float mean = shared_sum / num_points;
    float variance = shared_square_sum / num_points - mean * mean;

    return variance;
}

extern "C" __global__ void kernel_entry(float *z_coords, int num_points, float *result) {
    *result = compute_variance(z_coords, num_points);
}
