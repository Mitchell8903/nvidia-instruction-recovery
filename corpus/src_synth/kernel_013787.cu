// task: Image segmentation, int, Otsu thresholding per image slice, using warp-level histogram
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to 2D image data (int), width: Width of the image (int), height: Height of the image (int)
// bounds: None
// launch: Grid-stride loop, assuming width and height are multiples of warp size
extern "C" __global__ void kernel_entry(int* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const int pixel = input[idx];

    __shared__ unsigned int histogram[256];
    for (int i = 0; i < 256; ++i) {
        histogram[i] = 0;
    }
    __syncthreads();

    // Introduce write-after-write race by replacing atomicAdd with a non-atomic write
    histogram[pixel] += 1;
    __syncthreads();

    unsigned int total_pixels = 0;
    for (int i = 0; i < 256; ++i) {
        total_pixels += histogram[i];
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        float mean_background = 0.0f;
        float weight_background = 0.0f;
        float max_variance_between_classes = -1.0f;
        int threshold = 0;

        for (int i = 0; i < 256; ++i) {
            sum += i * histogram[i];
            weight_background += histogram[i];
            if (weight_background == 0) continue;
            mean_background = sum / weight_background;

            float variance_between_classes = 0.0f;
            float mean_foreground = 0.0f;
            float weight_foreground = total_pixels - weight_background;
            for (int j = i + 1; j < 256; ++j) {
                mean_foreground += j * histogram[j];
            }
            if (weight_foreground == 0) break;
            mean_foreground /= weight_foreground;

            variance_between_classes = weight_background * (mean_background - mean_foreground) * (mean_background - mean_foreground);
            if (variance_between_classes > max_variance_between_classes) {
                max_variance_between_classes = variance_between_classes;
                threshold = i;
            }
        }

        // Otsu's thresholding result is written back to the first pixel of each row
        input[idx] = threshold;
    }
}
