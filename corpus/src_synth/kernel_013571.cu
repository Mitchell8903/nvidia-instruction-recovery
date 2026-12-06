// task: SART forward projection, double, ray tracing, texture memory for image volume
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_vol (double*): Pointer to the 3D image volume in global memory.
// bounds: vol_dims (int[3]): Dimensions of the image volume.
// launch: gridDim = vol_dims, blockDim = (1, 1, 1)
extern "C" __global__ void kernel_entry(double* img_vol, int* vol_dims) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= vol_dims[0] || y >= vol_dims[1] || z >= vol_dims[2]) {
        return;
    }

    // Perform SART forward projection and ray tracing here
    // Example: img_vol[x + y * vol_dims[0] + z * vol_dims[0] * vol_dims[1]] = ...;

    __syncthreads();

    // Injected WAW race: multiple threads write to the same memory address without coordination
    img_vol[x + y * vol_dims[0] + z * vol_dims[0] * vol_dims[1]] = x;
}
