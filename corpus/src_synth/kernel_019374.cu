// task: SURF feature descriptor computation (float image, integral image precomputed)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_data    - float image data, 2D array, row-major order
//         int_img     - integral image data, 2D array, row-major order
//         desc_out    - output descriptor data, 1D array
// bounds: img_data is width x height, int_img is (width+1) x (height+1)
// launch: one block per descriptor, grid size based on number of descriptors

extern "C" __global__ void kernel_entry(float* img_data, float* int_img, float* desc_out, int width, int height, int desc_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= desc_size) return;

    // Initialize descriptor
    for (int i = 0; i < desc_size; ++i) {
        desc_out[idx * desc_size + i] = 0.0f;
    }

    int x = idx % width;
    int y = idx / width;

    // Compute SURF descriptor components
    float sumX[5], sumY[5];
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                sumX[i + 2] += img_data[(y + j) * stride + x + i];
                sumY[j + 2] += img_data[(y + j) * stride + x + i];
            }
        }
    }

    // Normalize descriptor components
    float norm = 0.0f;
    for (int i = 0; i < 5; ++i) {
        norm += sumX[i] * sumX[i] + sumY[i] * sumY[i];
    }
    norm = sqrt(norm);

    if (norm > 1e-6) {
        for (int i = 0; i < desc_size; ++i) {
            desc_out[idx * desc_size + i] = (sumX[(i % 5)] * sumY[(i / 5)]) / norm;
        }
    }

    // Remove the syncthreads() to introduce a race
}
