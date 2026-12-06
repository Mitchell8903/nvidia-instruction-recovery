// task: Perform a ghost cell update for a 3D periodic boundary using int8 data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array, out: output array, sizeX: size along X dimension, sizeY: size along Y dimension, sizeZ: size along Z dimension
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: (sizeX+16)/16 * (sizeY+16)/16 * (sizeZ+16)/16, 16, 16, 16
extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int sizeX, int sizeY, int sizeZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < sizeX && idy < sizeY && idz < sizeZ) {
        // Calculate ghost cell indices
        int idx_neg = (idx == 0) ? sizeX - 1 : idx - 1;
        int idy_neg = (idy == 0) ? sizeY - 1 : idy - 1;
        int idz_neg = (idz == 0) ? sizeZ - 1 : idz - 1;

        // Update output with values from ghost cells
        out[idx + idy * sizeX + idz * sizeX * sizeY] = in[idx_neg + idy_neg * sizeX + idz_neg * sizeX * sizeY];
    }
}
