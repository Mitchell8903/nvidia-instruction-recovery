// task: Compute 8x8 FDCT for grayscale image using shared memory tiling with __ldg for input (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input grayscale image data, out: output DCT coefficients
// bounds: grid.x == 1, block.x == 8
// launch: 1 block per row of the input image

extern "C" __global__ void kernel_entry(float* __restrict__ in, float* __restrict__ out) {
    const int tx = threadIdx.x;
    extern __shared__ float s[];

    // Load data from global memory to shared memory with __ldg
    if (tx < 8) {
        s[tx] = __ldg(in + blockIdx.x * 8 + tx);
    }
    __syncthreads();

    // Perform the FDCT using a simple 1D transform
    for (int k = 0; k < 8; ++k) {
        float sum = 0.0f;
        if (tx < 4) { // divergent_thread injection here
            for (int n = 0; n < 8; ++n) {
                sum += s[n] * cos(M_PI * (2 * n + 1) * (tx + 0.5) / 16);
            }
        }
        out[blockIdx.x * 64 + tx * 8 + k] = sum;
    }
}
