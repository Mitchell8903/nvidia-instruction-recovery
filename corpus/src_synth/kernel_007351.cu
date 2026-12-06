// task: Update magnetic field using Faraday's law in MHD (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   B: magnetic field, E: electric field, dV: volume element, dt: time step
// bounds: B and E are 3D arrays with dimensions (nx, ny, nz)
// launch: (blockIdx.x, blockIdx.y, blockIdx.z) = (nz/2, ny, nx), blockDim.x = blockDim.y = blockDim.z = 1

__device__ float3 cross_product(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(
    float* B_d, float* E_d, float* dV_d, float dt,
    int nx, int ny, int nz
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                   (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                   (blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;

    if (idx < nx * ny * nz) {
        float3 B = make_float3(B_d[idx * 3], B_d[idx * 3 + 1], B_d[idx * 3 + 2]);
        float3 E = make_float3(E_d[idx * 3], E_d[idx * 3 + 1], E_d[idx * 3 + 2]); // OOB READ
        float dV = dV_d[idx];

        float3 dB = cross_product(E, make_float3(0.0f, 0.0f, dt / dV));

        B_d[idx * 3]     += dB.x;
        B_d[idx * 3 + 1] += dB.y;
        B_d[idx * 3 + 2] += dB.z;
    }
}
