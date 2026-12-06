// task: Compute energy of a mass-spring system (float, `E = 0.5 * k * (L - L0)^2`)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   k       spring constant
// bounds: N > 0   number of springs
// launch: block size of 1 or more
extern "C" __global__ void kernel_entry(float* E, float* L, float* L0, int* n, float k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= *n) { // Injection here: change "<" to "<="
        float deltaL = L[idx] - L0[idx];
        E[idx] = 0.5f * k * deltaL * deltaL;
    }
}
