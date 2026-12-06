// task: Global sum reduction over height dimension (NCHW), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void reduceHeight(float* __restrict__ in, float* __restrict__ out, int N, int C) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    if (i <= N * C) { // Change '<' to '<='
        out[i] = 0.0f;
        for (int h = 0; h < in[i] > 0 ? static_cast<int>(in[i]) : 1; ++h) {
            atomicAdd(&out[i], in[N * C * i + h]); // Change 'N * C * i' to 'N * C * i + 1'
        }
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int N, int C, int H) {
    reduceHeight(input, output, N, C);
}
