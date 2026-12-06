// task: Compute SGD with momentum optimizer update for RNN weights (float32).
// injection_type: safe

#include <cuda_runtime.h>

// args:   w [in/out]: RNN weights to be updated, float32*, nweights
// bounds: nweights > 0, gridDim.x * blockDim.x >= nweights
// launch: One block per weight element

extern "C" __global__ void kernel_entry(float* w, const float* g, const float* m, float momentum, float lr, int nweights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nweights) return;

    // Bounds check for shared memory access
    extern __shared__ float s_g[];
    s_g[threadIdx.x] = g[idx];
    extern __shared__ float s_m[];
    s_m[threadIdx.x] = m[idx];

    __syncthreads();

    // Compute momentum update
    float new_m = momentum * s_m[threadIdx.x] - lr * s_g[threadIdx.x];
    w[idx] += new_m;

    __syncthreads();
}
