// task: Compute Ix_squared (double, Ix*Ix)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   Ix - input image gradient in x direction
// bounds: Ix is a pointer to an array of doubles with width * height elements
// launch: grid size (gridX, 1), block size (blockX, 1)

extern "C" __global__ void kernel_entry(double* Ix_squared, const double* Ix, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        Ix_squared[idx] = 2.0 * Ix[idx];  // Injected non-atomic write
    }
}
