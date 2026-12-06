// task: Convert a sparse 3D volume (COO format) to a dense 3D volume (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   coords - int* of shape (3, nnz) representing the COO coordinates, values - float* of length nnz representing the non-zero values, dense - float* of shape (nx, ny, nz)
// bounds: 0 <= coords[i] < nx for i in [0, 1, ..., 2*nnz), 0 <= values[i] < max_value, nx > 0, ny > 0, nz > 0
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float read_value(int* coords, float* values, int nnz) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= nnz) {  // Injected oob_read vulnerability
        return values[idx];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(int* coords, float* values, float* dense, int nx, int ny, int nz, int nnz) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;

    if (x >= nx || y >= ny || z >= nz) {
        return;
    }

    int idx = x + y * nx + z * nx * ny;
    dense[idx] = 0.0f;
}
