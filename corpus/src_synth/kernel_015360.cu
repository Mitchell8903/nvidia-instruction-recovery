// task: Interpolate `double` magnetic field and its gradient from a grid.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* field - output interpolated field
//         double* gradx - output interpolated x-gradient
//         double* grady - output interpolated y-gradient
//         double* gradz - output interpolated z-gradient
//         const double* gridField - input grid field data
//         const double* gridGradx - input grid gradient in x direction
//         const double* gridGrady - input grid gradient in y direction
//         const double* gridGradz - input grid gradient in z direction
//         int width - width of the grid
//         int height - height of the grid
//         int depth - depth of the grid
// launch: The number of threads per block is (16, 16, 1) and the number of blocks should cover the entire grid.
extern "C" __global__ void kernel_entry(double* field,
                                      double* gradx,
                                      double* grady,
                                      double* gradz,
                                      const double* gridField,
                                      const double* gridGradx,
                                      const double* gridGrady,
                                      const double* gridGradz,
                                      int width,
                                      int height,
                                      int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int z = 0; z < depth; ++z) {
        const long long index = static_cast<long long>(y) * width * depth + x * depth + z;
        field[index] = gridField[index];
        gradx[index] = gridGradx[index]; // Removed __syncthreads()
        grady[index] = gridGrady[index];
        gradz[index] = gridGradz[index];
    }
}
