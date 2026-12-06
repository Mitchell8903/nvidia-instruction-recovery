// task: 2D inverse Db2 DWT row-wise on half data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data, N: number of elements, stride: distance between elements
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N / 2

__device__ float db2_dec(float x1, float x2) {
    return (x1 - x2) / sqrt(2.0f);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N / 2) {
        float x1 = in[idx * stride];
        float x2 = in[(N - idx - 1) * stride];
        out[idx * stride] = db2_dec(x1, x2); // WAW race here
        out[(N - idx - 1) * stride] = db2_dec(x2, x1);
    }
}
