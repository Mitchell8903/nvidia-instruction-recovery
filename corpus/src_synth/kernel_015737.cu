// task: Evaluate shortwave `float` reflection by various surface types.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *output, const float *input, int width, int height, float reflectivity
// bounds: width > 0, height > 0, input points to valid data of size width * height
// launch: grid stride loop over the image
extern "C" __global__ void kernel_entry(float *output, const float *input, int width, int height, float reflectivity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = input[idx] * reflectivity;
    }
}
