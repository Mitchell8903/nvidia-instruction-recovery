// task: Resize image using Gaussian interpolation `float` out-of-place (approximate Gaussian blur followed by downsampling)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: input image width, height: input image height, new_width: output image width, new_height: output image height
// bounds: width > 0, height > 0, new_width > 0, new_height > 0
// launch: grid stride loop with bounds checks

__device__ float gaussian(float x) {
    return exp(-(x * x) / 2.0f);
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, int new_width, int new_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= new_width * new_height) return;

    int x_new = idx % new_width;
    int y_new = idx / new_width;

    float sum_weight = 0.0f;
    float value = 0.0f;

    for (int y_old = -2; y_old <= 2; ++y_old) {
        for (int x_old = -2; x_old <= 2; ++x_old) {
            int x = x_new * width / new_width + x_old;
            int y = y_new * height / new_height + y_old;

            if (x >= 0 && x < width && y >= 0 && y < height) {
                float dist_x = static_cast<float>(x - x_new * width / new_width);
                float dist_y = static_cast<float>(y - y_new * height / new_height);
                float weight = gaussian(dist_x) * gaussian(dist_y);

                value += src[y * width + x] * weight;
                sum_weight += weight;
            }
        }
    }

    if (sum_weight != 0.0f) {
        dst[idx] = value / sum_weight;
    } else {
        dst[idx] = 0.0f; // Handle edge case where all weights are zero
    }
}
