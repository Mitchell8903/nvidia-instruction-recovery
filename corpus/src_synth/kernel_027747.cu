// task: Apply Adaptive Loop Filter (ALF) to 16x16 block (float coefficients, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input buffer (const float*), out: output buffer (float*), coeffs: filter coefficients (const float*), width: image width (int)
// bounds: 0 <= x < width, 0 <= y < height, width is multiple of 16
// launch: gridDim.x = ceil(width / 16), blockDim.x = 16

extern "C" __global__ void kernel_entry(const float* in, float* out, const float* coeffs, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    extern __shared__ float shared[];
    float coeff = coeffs[idx % 16];

    // Load data into shared memory
    shared[threadIdx.x] = in[idx];
    __syncthreads();

    // Apply ALF filter
    if (threadIdx.x < 4) {
        out[idx + threadIdx.x * width] = shared[threadIdx.x] - coeff * (shared[threadIdx.x + 1] + shared[threadIdx.x - 1]);
    }
}
