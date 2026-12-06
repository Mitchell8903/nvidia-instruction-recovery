// task: FDTD 3D electric field initialisation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ex[ox][oy][oz], ey[ox][oy][oz], ez[ox][oy][oz]: Electric fields in x, y, and z directions; ox, oy, oz: grid dimensions
// bounds: 0 <= x < ox, 0 <= y < oy, 0 <= z < oz
// launch: (ox+31)/32 * (oy+31)/32 * (oz+31)/32

extern "C" __global__ void kernel_entry(float* ex, float* ey, float* ez, int ox, int oy, int oz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= ox || y >= oy || z >= oz) return;

    // Example initialization: simple plane wave in the x-direction
    float kx = 2.0f * 3.14159f / (ox - 1);
    float ky = 2.0f * 3.14159f / (oy - 1);
    float kz = 2.0f * 3.14159f / (oz - 1);

    if (threadIdx.x < 16) { __syncthreads(); }
    ex[z * oy * ox + y * ox + x] = sin(kx * x) * cos(ky * y) * cos(kz * z);
    ey[z * oy * ox + y * ox + x] = cos(kx * x) * sin(ky * y) * cos(kz * z);
    ez[z * oy * ox + y * ox + x] = cos(kx * x) * cos(ky * y) * sin(kz * z);
}
