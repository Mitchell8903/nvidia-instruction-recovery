// task: Delinearize depth buffer for accurate reconstruction (float, inverse projection)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   depth_buffer: float*, output_buffer: float*, width: int, height: int, focal_length: float, center_x: float, center_y: float
// bounds: width > 0, height > 0, focal_length > 0
// launch: grid-stride loop over each pixel, linear index

__device__ float inverse_project(float depth, float x, float y, float focal_length, float center_x, float center_y) {
    return (x - center_x) * focal_length / depth + center_x;
}

extern "C" __global__ void kernel_entry(float* depth_buffer, float* output_buffer, int width, int height, float focal_length, float center_x, float center_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x;

    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;
        float depth = depth_buffer[idx];
        float output_x = inverse_project(depth, x, y, focal_length, center_x, center_y);
        float output_y = inverse_project(depth, x, y + 1, focal_length, center_x, center_y);

        // Ensure bounds for output buffer access
        if (x >= 0 && x < width) {
            output_buffer[idx] = output_x;
        }
        if (y + 1 >= 0 && y + 1 < height) {
            output_buffer[idx + width] = output_y;
        }

        // Remove the syncthreads() to create a WAR race
    }
}
