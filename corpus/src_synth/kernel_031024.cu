// task: Ray tracing 2D for traveltime calculation (ray bend method), single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: [width*height] input image data, float32
// bounds: width > 0, height > 0, gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: at least one thread per pixel

extern "C" __global__ void kernel_entry(const float* __restrict__ input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    float value = input_image[idx]; // Out-of-bounds READ here

    // Perform traveltime calculation using ray bend method
    // Example: simple linear transformation for demonstration purposes
    output_image[idx] = value * 1.2f; // Adjust as needed for actual ray bending logic
}
