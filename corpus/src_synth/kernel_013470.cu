// task: Perform histogram matching between two images (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float linear_interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const float* input_image, const float* target_histogram,
                                        const int* input_size, const int* output_size, 
                                        float* output_image) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= output_size[0] || x >= input_size[0]) return;

    // Calculate cumulative distribution function (CDF) for target histogram
    __shared__ float cdf_target[256];
    int idx = threadIdx.x;
    if (idx < 256) {
        float hist_sum = 0.0f;
        for (int i = 0; i <= idx; ++i) {
            hist_sum += target_histogram[i];
        }
        cdf_target[idx] = hist_sum / input_size[0];
    }

    // Find the closest index in the CDF that is less than or equal to the CDF of the current pixel
    float input_value = linear_interpolate(0.0f, 255.0f, x / static_cast<float>(input_size[0]));
    int target_index = 0;
    for (int i = 1; i < 256; ++i) {
        if (cdf_target[i] >= input_value) break;
        target_index = i;
    }

    // Write the result to output image
    output_image[x] = static_cast<float>(target_index);  // Remove __syncthreads() here
}
