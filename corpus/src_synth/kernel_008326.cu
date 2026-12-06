// task: Canny edge detector: Hysteresis thresholding (first pass) `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: input image data (float), output_image: output image data (float), low_threshold: low threshold value (float), high_threshold: high threshold value (float)
// bounds: input_image and output_image are 2D arrays of the same size, low_threshold and high_threshold are scalars
// launch: kernel is launched with a grid of dim3((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y, 1)
extern "C" __global__ void kernel_entry(float* input_image, float* output_image, float low_threshold, float high_threshold, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float value = input_image[y * width + x]; // Vulnerable line: out-of-bounds read
        if (value >= high_threshold) {
            output_image[y * width + x] = 1.0f;
        } else if (value >= low_threshold) {
            output_image[y * width + x] = -1.0f; // Intermediate value to be processed in the second pass
        } else {
            output_image[y * width + x] = 0.0f;
        }
    }
}
