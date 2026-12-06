// task: FEM assemble local impedance matrix for MoM (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_u: input vector of floats, d_v: input vector of floats, d_M: output matrix of floats
// bounds: gridDim.x * blockDim.x must be greater than or equal to the size of d_u and d_v
// launch: 1D launch with gridDim.x = ceil(N / blockDim.x), where N is the size of d_u and d_v
extern "C" __global__ void kernel_entry(float* d_u, float* d_v, float* d_M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        float sum = 0.0f;
        for (int i = 0; i <= blockDim.x * gridDim.x; ++i) { // Change '<' to '<='
            sum += d_u[i] * d_v[i]; // Shift index by +1
        }
        d_M[idx] = sum;
    }
}
