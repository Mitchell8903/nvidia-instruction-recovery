// task: Perform 2D IFFT on a short-time spectrogram (double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    // Ensure we are within bounds
    if (blockIdx.x * blockDim.x + threadIdx.x >= width || blockIdx.y * blockDim.y + threadIdx.y >= height) {
        return;
    }

    // Calculate global index
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    idx *= width;
    idx += blockIdx.x * blockDim.x + threadIdx.x;

    // Perform 2D IFFT (simplified example)
    output[idx + 1] = input[idx]; // Out-of-bounds write

    __syncthreads();
}
