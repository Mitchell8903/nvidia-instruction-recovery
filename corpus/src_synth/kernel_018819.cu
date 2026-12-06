// task: Compute 2D image integral for efficient neighborhood sum using `float` values
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return (value < min_val) ? min_val : ((value > max_val) ? max_val : value);
}

extern "C" __global__ void kernel_entry(
    const float* input_image,
    float* output_image,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;
    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) {
                continue;
            }

            long long nidx = static_cast<long long>(ny) * width + nx;
            sum += input_image[nidx];
        }
    }

    output_image[idx] = clamp(sum, 0.0f, 255.0f);
}
