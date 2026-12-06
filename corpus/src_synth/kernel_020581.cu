// task: Compute a block of the one-electron potential matrix (V_pot = sum_A Z_A / |r-R_A|), float.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float distance(float4 r1, float4 r2) {
    float dx = r1.x - r2.x;
    float dy = r1.y - r2.y;
    float dz = r1.z - r2.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float4* R, int N, int* Zi, float2* Vpot) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    float2 sum_vpot = make_float2(0.0f, 0.0f);
    for (int k = 0; k <= N; ++k) { // Out-of-bounds read introduced here
        float r_ki = distance(R[k], R[i]);
        if (r_ki > 0) {
            sum_vpot.x += Zi[k] / r_ki;
        }
    }

    Vpot[i * N + j].x = sum_vpot.x;
}
