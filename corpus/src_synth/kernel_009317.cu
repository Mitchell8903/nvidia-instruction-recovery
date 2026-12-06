// task: Compute nucleosome positioning signals from ChIP-seq data (cross-correlation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input signal, y: reference profile, out: output correlation
// bounds: 0 <= i < N, 0 <= j < M, 0 <= k < P where N is input size, M is profile size, P is padding
// launch: grid-stride loop, each thread computes one element of the output

__device__ float dot_product(float* x, float* y, int len) {
    float sum = 0.0f;
    for (int k = 0; k < len; ++k) {
        sum += x[k] * y[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* out, int N, int M, int P) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float result = 0.0f;
        for (int j = 0; j <= M + P - 1; ++j) {
            int offset = j - P + M / 2;
            if (offset >= 0 && offset < N) {
                atomicAdd(&out[i], dot_product(x + offset, y, M));
            }
        }
    }
}
