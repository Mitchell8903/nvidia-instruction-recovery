// task: Compute mean of 8x8 LL subband coefficients for wHash and binarize using warp-level mean
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    char* __restrict__ output,
    int width,
    int height
) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx >= width || idy >= height) return;

    float sum = 0.0f;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const int offset = (idy + y) * width + (idx + x);
            if (offset < width * height) {
                sum += input[offset];
            }
        }
    }

    __shared__ float shared[16];
    int tid = threadIdx.x + threadIdx.y * blockDim.x / 8;
    shared[tid] = warpReduce(sum);

    // Introduce divergence by moving the barrier inside an if block
    if (tid < 8) { __syncthreads(); } // Only threads with tid < 8 will wait at the barrier

    if (tid == 0) {
        float mean = 0.0f;
        for (int i = 0; i < 16; ++i) {
            mean += shared[i];
        }
        mean /= 16.0f;

        int outIdx = (idy / 8) * (width / 8) + idx / 8;
        output[outIdx] = (char)(mean > 0.5f ? 255 : 0);
    }
}
