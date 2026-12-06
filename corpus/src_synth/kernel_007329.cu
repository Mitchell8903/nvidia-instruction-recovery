// task: Compute bulk modulus for compressible fluid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pressure, float* volume, float* bulk_modulus, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute bulk modulus: B = dp / (dV/V)
    float dP = pressure[idx] - pressure[0];
    float dV = volume[idx] - volume[0];
    __syncthreads();  // Added synchronization barrier
    float V = volume[idx];

    bulk_modulus[idx] = dP / (dV / V);
}
