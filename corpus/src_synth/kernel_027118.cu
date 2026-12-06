// task: Compute `float` quaternion Fourier transform and embed watermark into image.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* image, float* watermark, float* output, int width, int height, float alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    const int idx_out = idy * width + idx;
    float q_real = image[idx_out];
    float q_imag = 0.0f; // Assuming the imaginary part is not provided in the input

    // Compute quaternion Fourier transform
    for (int ky = -height / 2; ky <= height / 2; ++ky) { // Change '<' to '<='
        for (int kx = -width / 2; kx <= width / 2; ++kx) { // Change '<' to '<='
            const int idx_in = (idy + ky + height) % height * width + (idx + kx + width) % width;
            float q_real_in = image[idx_in];
            float q_imag_in = 0.0f;

            float exp_real = cos(2.0f * M_PI * (kx * idx / width + ky * idy / height));
            float exp_imag = sin(2.0f * M_PI * (kx * idx / width + ky * idy / height));

            q_real += q_real_in * exp_real - q_imag_in * exp_imag;
            q_imag += q_real_in * exp_imag + q_imag_in * exp_real;
        }
    }

    // Embed watermark
    float w_real = watermark[idx_out];
    float w_imag = 0.0f;

    q_real += alpha * w_real;
    q_imag += alpha * w_imag;

    output[idx_out] = q_real;
}
