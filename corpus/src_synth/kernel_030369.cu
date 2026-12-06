// task: MoM fill impedance matrix element for rooftop basis (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateMoM(float* __restrict__ x1, float* __restrict__ y1, float* __restrict__ z1, float* __restrict__ x2, float* __restrict__ y2, float* __restrict__ z2) {
    float dx = x2[threadIdx.x] - x1[threadIdx.x];
    float dy = y2[threadIdx.y] - y1[threadIdx.y];
    float dz = z2[threadIdx.z] - z1[threadIdx.z];
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float* __restrict__ x1, float* __restrict__ y1, float* __restrict__ z1, float* __restrict__ x2, float* __restrict__ y2, float* __restrict__ z2, float* __restrict__ result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1024) { // Injected out-of-bounds read vulnerability
        result[idx] = calculateMoM(x1 + idx, y1 + idx, z1 + idx, x2 + idx, y2 + idx, z2 + idx);
    }
}
