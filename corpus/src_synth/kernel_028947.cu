// task: Point cloud intensity normalization (float, min-max stretch)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float normalize(float value, float min_val, float max_val) {
    return (value - min_val) / (max_val - min_val);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared_min, shared_max;
    // Removed the guard to serialize writes from multiple threads
    shared_min = input[idx + idy * width];
    shared_max = input[idx + idy * width];

    __syncthreads();

    const int linear_idx = idx + idy * width;
    const float value = input[linear_idx];

    if (value < shared_min) shared_min = value; // Non-atomic write
    if (value > shared_max) shared_max = value; // Non-atomic write

    __syncthreads();

    output[linear_idx] = normalize(value, shared_min, shared_max);
}
