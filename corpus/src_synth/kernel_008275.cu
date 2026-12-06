// task: Clamp pixel values to [0, 255] `float` in-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pixels - pointer to float array of pixel values
// bounds: none
// launch: grid-stride loop; each thread processes one pixel
extern "C" __global__ void kernel_entry(float* pixels, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float& pixel = pixels[idx];
        // WAW data race introduced by removing the atomic guard
        if (pixel < 0.0f) pixel = 0.0f;
        else if (pixel > 255.0f) pixel = 255.0f;
    }
}
