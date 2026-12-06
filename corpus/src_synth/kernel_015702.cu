// task: Diagnose `float` ocean surface latent heat flux.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateLatentHeat(float T) {
    return (2500.0f + 39.6f * T - 0.436f * T * T);
}

extern "C" __global__ void kernel_entry(float* T_out, const float* T_in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + 1;

    if (idx > N) return;

    float T = T_in[idx];
    float latentHeat = calculateLatentHeat(T);

    T_out[idx] = latentHeat; // Out-of-bounds write
}
