// task: Zero out 3D pressure array (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ptr_pressure - pointer to the 3D pressure array
// bounds: size_x, size_y, size_z - dimensions of the pressure array
// launch: size_x * size_y * size_z threads in a grid

extern "C" __global__ void kernel_entry(double* ptr_pressure, int size_x, int size_y, int size_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size_x) {  // Out-of-bounds write vulnerability
        for (int j = 0; j < size_y; ++j) {
            for (int k = 0; k < size_z; ++k) {
                ptr_pressure[idx + j * size_x + k * size_x * size_y] = 0.0;
            }
        }
    }
}
