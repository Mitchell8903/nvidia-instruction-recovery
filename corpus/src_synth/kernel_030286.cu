// task: FDTD 3D H-field update using __shfl_xor_sync for data exchange (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h_field [inout]: input/output electromagnetic field, size (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: blocks per grid ((nz + bsZ - 1) / bsZ, (ny + bsY - 1) / bsY, (nx + bsX - 1) / bsX), block size (bsX, bsY, bsZ)
extern "C" __global__ void kernel_entry(float* h_field, int nx, int ny, int nz, int bsX, int bsY, int bsZ) {
    const long long idx = blockIdx.x * bsX + threadIdx.x;
    const long long idy = blockIdx.y * bsY + threadIdx.y;
    const long long idz = blockIdx.z * bsZ + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) {
        return;
    }

    // Compute H-field update using __shfl_xor_sync
    float h_x = h_field[idz * ny * nx + idy * nx + idx];
    float h_y = h_field[(idz + 1) * ny * nx + idy * nx + idx];
    float h_z = h_field[idz * ny * nx + (idy + 1) * nx + idx];

    // Exchange data using __shfl_xor_sync
    const int offset = blockDim.x;
    float h_x_next = __shfl_xor_sync(0xFFFFFFFF, h_x, 1);
    float h_y_next = __shfl_xor_sync(0xFFFFFFFF, h_y, 2);

    if (threadIdx.x == 0) {
        h_field[idz * ny * nx + idy * nx + idx] = h_x_next;
        h_field[(idz + 1) * ny * nx + idy * nx + idx + 1] = h_y_next; // OOB write
    }
}
