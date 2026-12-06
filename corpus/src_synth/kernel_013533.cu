// task: 3D FDK backprojection, trilinear interpolation, float, atomic accumulation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data: input volume data, float*
//         proj_data: projection data, float*
//         output: backprojected image, float*
//         dim_x: volume dimensions, int[3]
//         dim_y: volume dimensions, int[3]
//         dim_z: volume dimensions, int[3]
//         grid_size: grid size for CUDA launch, int[3]
//         block_size: block size for CUDA launch, int[3]
// bounds: 0 <= i < dim_x, 0 <= j < dim_y, 0 <= k < dim_z
// launch: any valid grid/block configuration
extern "C" __global__ void kernel_entry(float* src_data, float* proj_data, float* output, int dim_x, int dim_y, int dim_z) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= dim_x || idy >= dim_y || idz >= dim_z) return;

    float x, y, z;
    // Perform inverse FDK transform to get coordinates
    // ...

    int x0, x1, y0, y1, z0, z1;
    float wx, wy, wz;
    // Compute trilinear interpolation indices and weights
    // ...

    float interpolated_value = 0.0f;
    // Perform trilinear interpolation
    // ...

    if (threadIdx.x < blockDim.x / 2) {
        atomicAdd(&output[idz * dim_y * dim_x + idy * dim_x + idx], interpolated_value);
    }

    __syncthreads();

    // Continue with the rest of the kernel logic
    // ...
}
