// task: FDTD 3D update using a batched approach for multiple scenarios (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to 3D array of floats, size: number of elements in the array
// bounds: data is a valid 3D array with dimensions nx * ny * nz
// launch: gridDim.x = ceil(nx / blockDim.x), gridDim.y = ceil(ny / blockDim.y), gridDim.z = ceil(nz / blockDim.z)
extern "C" __global__ void kernel_entry(float* data, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nx)) return;

    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    if (idy >= static_cast<long long>(ny)) return;

    long long idz = blockIdx.z * blockDim.z + threadIdx.z;
    if (idz >= static_cast<long long>(nz)) return;

    int linearIdx = idx + idy * nx + idz * nx * ny; // Original index calculation
    data[linearIdx + 1] += 1.0f; // Increment the element at linearIdx by 1, out-of-bounds write
}
