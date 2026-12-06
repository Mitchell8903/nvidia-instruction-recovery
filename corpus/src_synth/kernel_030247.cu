// task: FDTD 3D Ex update with texture cached material properties (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ex_update: Pointer to the electric field x component
// bounds: [0, nx-1] x [0, ny-1] x [0, nz-1]
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float getMaterialProperty(float* texCache, int index) {
    return texCache[index];
}

extern "C" __global__ void kernel_entry(float* ex_update, float* ex_update_new, float* mat_properties, const int nx, const int ny, const int nz) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;
    const long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    const long long index = k * nx * ny + j * nx + i;
    float material_property = getMaterialProperty(mat_properties, index);

    // Inject WAW race by removing the atomic update
    ex_update_new[index] = ex_update[index] - material_property * ex_update[index];
}
