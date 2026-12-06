// task: Binomial tree (CRR) factors calculation (u, d, p) (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* d, float* p, float r, float q, float dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1 && i <= gridDim.x * blockDim.x - 1) { // Change '<' to '<='
        u[i] = exp(r * dt);
        d[i] = exp(-r * dt);
        p[i] = (q - d[i]) / (u[i] - d[i]);
    }
}
