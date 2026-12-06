// task: Canny edge detector: Compute gradient magnitude and non-maximal suppression (fused)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: pointer to input image data (float)
//         output_image: pointer to output image data (float)
//         width: image width (int)
//         height: image height (int)
// bounds: width, height > 0
// launch: gridDim.x * blockDim.x = ceil(width / 2.0), gridDim.y * blockDim.y = ceil(height / 2.0)

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 1 && y < height - 1) {
        const int idx = y * width + x;
        const float dx = input_image[idx + 1] - input_image[idx]; // OOB read here
        const float dy = input_image[idx + width] - input_image[idx];

        const float magnitude = sqrtf(dx * dx + dy * dy);

        // Non-maximal suppression
        if (magnitude > 0.0f) {
            const float threshold = 0.5f;
            const float neighbor1 = input_image[idx + 1 + width];
            const float neighbor2 = input_image[idx - 1 + width];
            const float neighbor3 = input_image[idx + 2];
            const float neighbor4 = input_image[idx - 2];

            if (magnitude > neighbor1 && magnitude > neighbor2 && magnitude > neighbor3 && magnitude > neighbor4) {
                output_image[idx] = magnitude;
            } else {
                output_image[idx] = 0.0f;
            }
        } else {
            output_image[idx] = 0.0f;
        }
    }
}
