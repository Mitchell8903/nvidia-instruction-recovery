// task: Update `float` conserved variables using RK3 time integration on a 3D grid.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* f_out, const float* f_in, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    // RK3 coefficients
    const float a1 = 1.0f / 4.0f;
    const float a2 = 3.0f / 8.0f;
    const float a3 = 12.0f / 13.0f;
    const float b1 = 1.0f / 24.0f;
    const float b2 = 9.0f / 40.0f;
    const float b3 = 6.0f / 5.0f;

    // RK3 stages
    __shared__ float f_s[3];
    f_s[0] = f_in[x * ny * nz + y * nz + z];
    f_s[1] = f_in[x * ny * nz + y * nz + z] * a2;
    f_s[2] = f_in[x * ny * nz + y * nz + z] * a3;

    // Move sync here to cause RAW race
    __syncthreads();

    // Update conserved variables
    f_out[x * ny * nz + y * nz + z] = (f_s[0] * b1) + (f_s[1] * b2) + (f_s[2] * b3);
}
