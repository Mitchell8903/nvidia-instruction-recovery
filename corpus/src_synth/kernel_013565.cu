// task: 2D FBP ramp filter, float, using shared memory for 1D FFT kernel
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data, width: image width, height: image height
// bounds: width > 0, height > 0, in and out are properly aligned and allocated
// launch: grid stride loop with implicit bounds check

extern "C" __global__ void kernel_entry(float* __restrict__ in, float* __restrict__ out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_fft[128];

    // Perform 1D FFT on the input data using shared memory
    // Assume the input is a real signal, and we need to compute the complex FFT
    // Here, we use a simplified version of the FFT for demonstration purposes

    const int idx = y * width + x;
    s_fft[threadIdx.x] = in[idx];
    // Removed __syncthreads() here

    // Perform the 1D FFT using the shared memory
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (threadIdx.x >= stride) continue;
        const int j = threadIdx.x + stride;
        const float x_real = s_fft[threadIdx.x];
        const float y_real = s_fft[j];
        const float x_imag = 0.0f;
        const float y_imag = 0.0f; // For real input, imaginary part is zero

        const float cos_val = __cosf(2 * M_PI * threadIdx.x * j / blockDim.x);
        const float sin_val = __sinf(2 * M_PI * threadIdx.x * j / blockDim.x);

        s_fft[threadIdx.x] = x_real + cos_val * y_real - sin_val * y_imag;
        s_fft[j] = -sin_val * y_real - cos_val * y_imag;
    }
    __syncthreads();

    // Store the result back to global memory
    out[idx] = s_fft[0];
}
