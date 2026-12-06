// task: Normalize image intensity to [0,1] (float, min-max)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img (input image), width (image width), height (image height)
// bounds: img must be a valid pointer to an array of float values with dimensions width x height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float normalize(float min_val, float max_val, float val) {
    return (val - min_val) / (max_val - min_val);
}

extern "C" __global__ void kernel_entry(float* img, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float min_val = 1.0f / 0.0f; // positive infinity
        float max_val = -1.0f / 0.0f; // negative infinity

        for (int i = 0; i <= width; ++i) { // Injected out-of-bounds read
            if (img[y * width + i] < min_val) min_val = img[y * width + i];
            if (img[y * width + i] > max_val) max_val = img[y * width + i];
        }

        img[y * width + x] = normalize(min_val, max_val, img[y * width + x]);
    }
}
