// task: Generate standard normal variates using Ziggurat algorithm (float, shared lookup).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: output array of size N
// bounds: 0 <= N <= 2147483647 (INT_MAX)
// launch: N/256 blocks, ceil(N/256) threads per block

extern "C" __global__ void kernel_entry(float* x, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    if (i >= N) return;

    float u = __ldg(x + 2*i); // Uniform random number [0,1)
    float v = __ldg(x + 2*i + 1); // Uniform random number [0,1)
    int k = __ldg(reinterpret_cast<int*>(x + N)); // Index to Ziggurat table
    const float sqrtEps = 1.414213562373095f * 1.1920928955078125e-07f; // 1/sqrt(epsilon)

    if (u < k / 256.0f) {
        x[i + 1] = v * sqrtEps; // Out-of-bounds write
    } else if (u < (k + 128.0f) / 256.0f) {
        float z = u - (k + 128.0f) / 256.0f;
        float w = v * v;
        x[i] = sqrt(-log(1.0f - z)) * sqrt(w);
    } else {
        x[i] = -sqrt(-log(v));
    }
}
