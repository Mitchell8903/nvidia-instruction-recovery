// task: Forward integer DCT 8x8 (int16_t, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input data of size 64 int16_t elements
// bounds: none
// launch: gridDim.x * blockDim.x must be >= 64; blockDim.x must be a power of 2
extern "C" __global__ void kernel_entry(int16_t* in) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= 64) return;

    __shared__ int16_t shared[8][8];

    // Load data into shared memory
    for (int i = 0; i < 8; ++i) {
        shared[tid / 8][tid % 8] = in[gid + i * blockDim.x];
    }
    __syncthreads();

    // DCT computation
    int16_t result[8][8];
    for (int k = 0; k < 8; ++k) {
        float sum = 0.0f;
        float alpha = (k == 0) ? 1.0f : 2.0f;
        for (int n = 0; n < 8; ++n) {
            sum += shared[n][tid % 8] * cos(M_PI * k * (2 * n + 1) / (2 * 8));
        }
        result[tid / 8][k] = static_cast<int16_t>(alpha * sum / sqrt(8.0f));
    }

    // Store results back to global memory
    for (int i = 0; i < 8; ++i) {
        in[gid + i * blockDim.x] = result[tid % 8][i];
    }
}
