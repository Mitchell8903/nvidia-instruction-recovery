// task: Apply 8x8 Inverse DCT to a block using warp-level shuffles for row/column operations (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data
// bounds: in is 64 elements wide, out is 64 elements wide
// launch: 1 block of 256 threads

extern "C" __global__ void kernel_entry(float* in, float* out) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    __shared__ float s_in[64];
    s_in[tid] = in[idx];
    __syncthreads();

    // Inverse DCT on rows (warp-level shuffle)
    for (int i = 0; i < 8; ++i) {
        int row = tid / 8;
        int col = tid % 8;

        float sum = 0.0f;
        for (int l = 0; l < 8; ++l) {
            sum += s_in[row * 8 + l] * __cosf((2 * row + 1) * (2 * l + 1) * M_PI / 16);
        }
        // WAW data race vulnerability: multiple threads write to the same address
        s_in[idx % 8] = sum;
    }

    // Apply Inverse DCT on columns (warp-level shuffle)
    for (int i = 0; i < 8; ++i) {
        int row = tid / 8;
        int col = tid % 8;

        float sum = 0.0f;
        for (int l = 0; l < 8; ++l) {
            sum += s_in[l * 8 + col] * __cosf((2 * col + 1) * (2 * l + 1) * M_PI / 16);
        }
        // WAW data race vulnerability: multiple threads write to the same address
        s_in[idx % 8] = sum;
    }

    // Store result back to global memory
    out[idx] = s_in[tid];
}
