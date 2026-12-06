// task: Perform 3D IFFT plane-wise pass for double2 data
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   idata - input data, odata - output data, dimX, dimY, dimZ - dimensions of the 3D volume
// bounds: idata and odata must be allocated with sufficient space to hold dimX*dimY*dimZ elements
// launch: dim3(1, 1, 1) grid, dim3(dimX, dimY, dimZ) block

extern "C" __global__ void kernel_entry(double2* idata, double2* odata, int dimX, int dimY, int dimZ) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Remove bounds check
    // if (idx < dimX && idy < dimY && idz < dimZ) {
        odata[idx + idy * dimX + idz * dimX * dimY] = idata[idx + idy * dimX + idz * dimX * dimY];
    // }
}
