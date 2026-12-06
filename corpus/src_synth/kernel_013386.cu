// task: Apply a frequency domain filter (e.g., low-pass) to a 2D image (complex float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height, int pitch_in, int pitch_out, float low_pass_cutoff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_input[16][16];
    __shared__ float shared_output[16][16];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const long long idx_in = static_cast<long long>(y * pitch_in + x);
    const long long idx_out = static_cast<long long>(ty * pitch_out + tx);

    // Load data into shared memory
    if (tx < width && ty < height) {
        shared_input[ty][tx] = input[idx_in];
    }

    __syncthreads();

    // Perform frequency domain filtering
    float real = 0.0f;
    float imag = 0.0f;

    for (int ky = 0; ky < 16; ++ky) {
        for (int kx = 0; kx < 16; ++kx) {
            const float kx_val = static_cast<float>(2 * kx - width);
            const float ky_val = static_cast<float>(2 * ky - height);

            // Compute frequency
            const float freq = sqrt(kx_val * kx_val + ky_val * ky_val);

            // Apply low-pass filter
            if (freq <= low_pass_cutoff) {
                real += shared_input[ky][kx];
                imag = 0.0f; // Removed the conditional and made it unconditional to introduce a WAW race
            }
        }
    }

    // Store result back to global memory
    if (tx < width && ty < height) {
        output[idx_out] = real;
    }
}
