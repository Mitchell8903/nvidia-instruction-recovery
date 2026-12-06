// task: Fused 5x5 Box blur and power law transform on float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define KERNEL_SIZE 5
#define HALF_KERNEL (KERNEL_SIZE / 2)

__device__ float box_blur(float* img, int width, int height, long long idx) {
    float sum = 0.0f;
    for (int y = -HALF_KERNEL; y <= HALF_KERNEL; ++y) {
        for (int x = -HALF_KERNEL; x <= HALF_KERNEL; ++x) {
            int nx = idx % width + x;
            int ny = idx / width + y;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += img[ny * width + nx];
            }
        }
    }
    return sum / (KERNEL_SIZE * KERNEL_SIZE);
}

__device__ float power_law(float value, float exponent) {
    return powf(value, exponent);
}

extern "C" __global__ void kernel_entry(
    float* input_img,
    float* output_img,
    int width,
    int height,
    float blur_exponent,
    float power_exponent
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float blurred_value = box_blur(input_img, width, height, idx);
    float transformed_value = power_law(blurred_value, power_exponent);

    // Inject WAW data race vulnerability
    output_img[idx] = transformed_value; // Remove the conditional guard to allow multiple threads to write to the same address
}
