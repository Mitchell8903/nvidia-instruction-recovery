// task: Extract watermark from 3D-DWT HH sub-band coefficients for `float` video.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Example operation: copy HH sub-band coefficients directly
    d_output[z * height * width + y * width + x] = d_input[z * height * width + y * width + x];

    if (threadIdx.x < 16) { __syncthreads(); }  // Introduce barrier divergence
}
