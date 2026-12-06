// task: Apply absorbing boundary conditions (float) by resetting velocities to zero.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vel: velocity array of floats
// bounds: grid size is (nx, ny), bounds are 0 <= i < nx and 0 <= j < ny
// launch: 1D grid with size equal to the number of rows (ny)
extern "C" __global__ void kernel_entry(float* vel, int nx, int ny) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ny) return;

    for (long long i = 0; i < nx; ++i) {
        // WAW data race vulnerability: plain non-atomic write instead of atomicAdd
        vel[j * nx + i] = static_cast<float>(i);
    }
}
