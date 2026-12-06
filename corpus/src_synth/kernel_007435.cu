// task: Compute the acoustic impedance of the fluid (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rho [density], c [speed of sound]
// bounds: density and speed of sound are positive floats
// launch: any grid/block size

__device__ float acoustic_impedance(float rho, float c) {
    return rho * c;
}

extern "C" __global__ void kernel_entry(const float* rho, const float* c, float* Z, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Introduce out-of-bounds read by changing '<' to '<='
        Z[idx] = acoustic_impedance(rho[idx], c[idx]);
    }
}
