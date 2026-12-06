// task: Compute grid source term for Poisson equation (float, charge density).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_ptr: pointer to input charge density array
// bounds: src_ptr is a 2D array with dimensions width x height
// launch: gridDim.x = gridDim.y = 1, blockDim.x * blockDim.y equals the size of the src_ptr array

__device__ float get_value(float* arr, int width, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < width) {
        return arr[y * width + x];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* src_ptr, float* dst_ptr, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * width) {
        return;
    }

    int x = idx % width;
    int y = idx / width;

    // Injected vulnerability: missing __syncthreads() after write
    float value = get_value(src_ptr, width, x, y);
    float sum = 0.0f;

    // Race condition here: read happens before the previous write is visible to other threads
    sum += get_value(src_ptr, width, x + 1, y);
    sum += get_value(src_ptr, width, x - 1, y);
    sum += get_value(src_ptr, width, x, y + 1);
    sum += get_value(src_ptr, width, x, y - 1);

    dst_ptr[idx] = value * (-4.0f) + sum;
}
