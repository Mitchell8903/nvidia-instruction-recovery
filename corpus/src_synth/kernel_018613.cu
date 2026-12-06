// task: Canny edge detector: Hysteresis thresholding pass for weak/strong edges
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   image_data: pointer to input image data, of type float* (input)
//         output_data: pointer to output image data, of type char* (output)
//         width: width of the image in pixels
//         height: height of the image in pixels
//         low_threshold: low threshold for hysteresis, of type float
//         high_threshold: high threshold for hysteresis, of type float
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* image_data, char* output_data, int width, int height, float low_threshold, float high_threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float pixel_value = image_data[idx];

    // Remove the __syncthreads() here
    if (pixel_value < low_threshold) {
        output_data[idx] = 0;
    } else if (pixel_value > high_threshold) {
        output_data[idx] = 255;
    } else {
        // Perform hysteresis thresholding
        bool is_strong_edge = false;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const int nx = x + dx;
                const int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    const float neighbor_value = image_data[ny * width + nx];
                    if (neighbor_value > high_threshold) {
                        is_strong_edge = true;
                        break;
                    }
                }
            }
            if (is_strong_edge) break;
        }

        output_data[idx] = is_strong_edge ? 255 : 0;
    }
}
