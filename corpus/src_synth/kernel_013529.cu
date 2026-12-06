// task: 3D FDK backprojection, trilinear interpolation, double, global memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_output: output volume (double*), sizeX: X dimension of output, sizeY: Y dimension of output, sizeZ: Z dimension of output, 
//         d_input: input projection (double*), sizeT: time frames of input, sizeA: angles of input
// bounds: 0 <= x < sizeX, 0 <= y < sizeY, 0 <= z < sizeZ, 0 <= t < sizeT, 0 <= a < sizeA
// launch: One block per output voxel, with linearized indices.
extern "C" __global__ void kernel_entry(double* d_output, int sizeX, int sizeY, int sizeZ, double* d_input, int sizeT, int sizeA) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeX * sizeY * sizeZ) return;

    const int x = idx % sizeX;
    const int y = (idx / sizeX) % sizeY;
    const int z = idx / (sizeX * sizeY);

    double sum = 0.0;
    for (int t = 0; t < sizeT; ++t) {
        for (int a = 0; a < sizeA; ++a) {
            // Interpolation logic here
        }
    }

    d_output[idx] = sum;
}
