// task: Fused windowing, FFT, and magnitude filtering for float (e.g., high-pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, kernel_size: size of the convolution kernel, threshold: magnitude threshold for filtering
// bounds: input and output have same dimensions, kernel_size is odd and positive
// launch: grid stride loop over output elements

__device__ float compute_magnitude(float* real, float* imag) {
    return sqrtf(real[0] * real[0] + imag[0] * imag[0]);
}

extern "C" __global__ void kernel_entry(float* input_real, float* input_imag, float* output_real, float* output_imag, int width, int height, int kernel_size, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int kernel_radius = kernel_size / 2;
    const long long input_index = ((long long)idy * width + idx);

    float real_sum = 0.0f;
    float imag_sum = 0.0f;

    for (int ky = -kernel_radius; ky <= kernel_radius; ++ky) {
        for (int kx = -kernel_radius; kx <= kernel_radius; ++kx) {
            const int xi = idx + kx;
            const int yi = idy + ky;

            if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                const long long real_index = ((long long)yi * width + xi);
                real_sum += input_real[real_index];
                imag_sum += input_imag[real_index];
            }
        }
    }

    output_real[input_index] = real_sum / kernel_size;
    output_imag[input_index] = imag_sum / kernel_size;

    float magnitude = compute_magnitude(&output_real[input_index], &output_imag[input_index]);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (magnitude < threshold) {
        output_real[input_index] = 0.0f;
        output_imag[input_index] = 0.0f;
    }
}
