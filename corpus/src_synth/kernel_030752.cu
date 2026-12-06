// task: Granular synthesis grain generation with envelope shaping (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* output - output array to store grains
//         int width     - width of the output array
//         int height    - height of the output array
//         float freq    - frequency parameter for grain generation
//         float amp     - amplitude parameter for grain generation
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over x and y
extern "C" __global__ void kernel_entry(float* output, int width, int height, float freq, float amp) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Inject out-of-bounds read vulnerability
    if (x <= width && y <= height) {  // Change < to <=
        // Example grain generation formula
        float grain = sin(freq * x * y) * amp;
        output[y * width + x] = grain;  // Original line, unchanged
    }
}
