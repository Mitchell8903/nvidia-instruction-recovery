// task: Simulate shear transformation on `float` image using texture fetches.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image: Input float image data
//         output_image: Output float image data after shear transformation
//         width: Width of the image
//         height: Height of the image
//         shear_factor: Shear factor for the transformation
// bounds: width and height must be positive integers, shear_factor should be within a reasonable range
// launch: Grid size is (width/16 + 1, height/16 + 1), block size is (16, 16)

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height, float shear_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx_in = y * width + x;
    __shared__ float shared_data[16][17];

    // Load data into shared memory
    for (int i = 0; i < 16; ++i) {
        if (x + i < width && y < height) {
            shared_data[i][threadIdx.x] = input_image[idx_in + i * width];
        } else {
            shared_data[i][threadIdx.x] = 0.0f;
        }
    }

    // Shear transformation
    float result = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int new_x = x + i - static_cast<int>(shear_factor * y);
        if (new_x >= 0 && new_x < width) {
            result += shared_data[i][threadIdx.x];
        }
    }

    // Write back to output image
    const int idx_out = y * width + x;
    output_image[idx_out] = result;

}
