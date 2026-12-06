// task: Extract `half` watermark from image by analyzing Gabor filter bank coefficients.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_image: input grayscale image data, width: image width, height: image height, output_watermark: output half-watermark data
// bounds: src_image is a 2D array with width * height elements, output_watermark is a 1D array of size width
// launch: gridDim.x and blockDim.x must both be equal to the number of columns in the image (width)

__device__ float gabor_filter(float x, float y, float sigma, float theta) {
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);
    float a = 1 / (2 * M_PI * powf(sigma, 4));
    float b = -0.5 / powf(sigma, 2);
    float c = -(x * x + y * y) * b;
    float d = -((x * cos_theta + y * sin_theta) * (x * cos_theta + y * sin_theta)) * b;
    return a * expf(c + d);
}

extern "C" __global__ void kernel_entry(const char* src_image, int width, int height, float* output_watermark) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        float gx = gabor_filter(x, y, 1.5f, M_PI / 4);
        float gy = gabor_filter(x, y, 1.5f, 3 * M_PI / 4);
        sum += (float)(src_image[y * width + x]) * (gx * gx + gy * gy);
    }

    output_watermark[x] = sum;
}
