// task: Update a turbulence model variable (e.g., R_tilda for SA) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* rtilda, float* u, float* v, float* w, int nx, int ny, int nz
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: grid stride loop over x, y, z

__device__ float turbulence_model(float u, float v, float w) {
    // Example turbulence model function
    return (u * u + v * v + w * w);
}

extern "C" __global__ void kernel_entry(float* rtilda, float* u, float* v, float* w, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        float u_val = u[z * ny * nx + y * nx + x];
        float v_val = v[z * ny * nx + y * nx + x];
        float w_val = w[z * ny * nx + y * nx + x];

        __syncthreads(); // Remove this to introduce the race

        rtilda[z * ny * nx + y * nx + x] = turbulence_model(u_val, v_val, w_val);
    }
}
