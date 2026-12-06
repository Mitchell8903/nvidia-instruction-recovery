// task: Perform 8x8 Forward DCT using shared memory for block transposition (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of 8x8 elements, out: output array of 8x8 elements
// bounds: gridDim.x * blockDim.x = 8, blockDim.y = 8
// launch: 1 block

extern "C" __global__ void kernel_entry(float* in, float* out) {
    __shared__ float shared[64];

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 8 && y < 8) {
        shared[threadIdx.y * 8 + threadIdx.x] = in[y * 8 + x];
    }

    __syncthreads();

    int u, v;
    for (u = 0; u < 8; ++u) {
        float sum = 0.0f;
        for (v = 0; v < 8; ++v) {
            sum += shared[v * 8 + u] * cos(((2 * threadIdx.x + 1) * v * M_PI) / 16);
        }
        out[u * 8 + threadIdx.y] += sum;
    }
}
