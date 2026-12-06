// task: Apply `int8` quantized Adam optimizer update with `float` moments.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g: gradient (char), m: momentum (float), v: velocity (float)
// bounds: N: number of elements, M: batch size, D: feature dimension
// launch: 1D grid with block size B

extern "C" __global__ void kernel_entry(char* g, float* m, float* v, int N, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float sm[256];
    int tid = threadIdx.x;
    int i = idx / D;
    int d = idx % D;

    // Initialize shared memory
    sm[tid] = 0.0f;
    __syncthreads();

    if (i < M && d < D) {
        float grad = static_cast<float>(g[idx]);
        m[i * D + d] += grad;  // Out-of-bounds write: m[i * D + d]
        v[i * D + d] += grad * grad;

        float nm = m[i * D + d];
        float nv = v[i * D + d];

        // Adam update
        sm[tid] = nm / (1.0f - pow(0.9f, i)) * sqrt(1.0f - pow(0.999f, i));
        __syncthreads();

        g[idx] = static_cast<char>(sm[tid] / (nv + 1e-8f) * 127.0f);
    }
}
