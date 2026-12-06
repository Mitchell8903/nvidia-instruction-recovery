// task: Compute 2D batched C2R float IFFT with dynamic image dimensions
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: 2D complex float array of shape (batch, height, width), in row-major order
// bounds: batch > 0, height > 0, width > 0, input is dynamically allocated and padded to multiple of 32
// launch: grid-stride loop over batches, blocks per block = ceil(height / 32) x ceil(width / 32)
extern "C" __global__ void kernel_entry(float* input, int batch, int height, int width) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch)) return;

    for (int y = threadIdx.y; y < height; y += blockDim.y) {
        float real = 0.0f, imag = 0.0f;
        for (int x = 0; x < width; ++x) {
            const int offset = idx * height * width + y * width + x;
            real += input[offset];
            imag += 0.0f; // Assuming imaginary part is zero for IFFT
        }
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            const int offset = idx * height * width + y * width;
            input[offset] = real;
            input[offset + 1] = imag; // This should be zero after IFFT
        }
    }
}
