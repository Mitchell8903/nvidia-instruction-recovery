// task: Global sum reduction over width dimension (NCHW), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data[N][C][H][W], output_data[C][H][1]
// bounds: N, C, H, W are positive integers
// launch: 1D grid with block size (N, 1, 1)

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int N, int C, int H, int W) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    extern __shared__ float sdata[];
    float sum = 0.0f;

    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            const int idx = n * C * H * W + c * H * W + h * W;
            if (idx < N * C * H * W) {
                sum += input_data[idx]; // Injected oob_read vulnerability
            }
        }
    }

    sdata[threadIdx.x] = warpReduce(sum);
    __syncthreads();

    if (threadIdx.x == 0) {
        output_data[n] = sdata[0];
    }
}
