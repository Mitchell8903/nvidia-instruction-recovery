// task: Erosion of a 2D `float` mask with a line-shaped kernel (e.g., vertical line 5x1)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fminf(fmaxf(value, min), max);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int kernel_size, int kernel_offset) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float shared_input[256];
        int idx = threadIdx.x;
        shared_input[idx] = input[y * width + x]; // Move sync before write
        __syncthreads();

        float result = 0.0f;
        for (int k = -kernel_size / 2; k <= kernel_size / 2; ++k) {
            int ky = y + k + kernel_offset;
            if (ky >= 0 && ky < height) {
                result += shared_input[idx];
            }
        }
        output[y * width + x] = clamp(result / kernel_size, 0.0f, 1.0f);
    }
}
