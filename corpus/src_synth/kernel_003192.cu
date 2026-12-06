// task: Evaluate material properties using int8 texture data (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *output, const int8_t *input, int width, int height
// bounds: 0 <= x < width and 0 <= y < height for input access
// launch: grid-stride loop over (width, height)
extern "C" __global__ void kernel_entry(float *output, const int8_t *input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int linear_index = y * width + x;
        float value = static_cast<float>(input[linear_index]);
        output[linear_index] = value / 255.0f; // Removed atomic operation
    }
}
