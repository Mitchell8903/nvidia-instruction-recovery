// task: Apply WENO-5 reconstruction for scalar advection (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int nx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx - 1) return; // Bounds check

    const float& u0 = input[idx - 1];
    const float& u1 = input[idx];
    const float& u2 = input[idx + 1];
    const float& u3 = input[idx + 2];
    const float& u4 = input[idx + 3];

    // WENO-5 weights calculation
    float w0, w1, w2;
    // ... (weights calculation code here)

    // WENO-5 reconstruction
    float recon;
    // ... (reconstruction code here)

    output[idx] = recon; // Race condition here: read before write
}
