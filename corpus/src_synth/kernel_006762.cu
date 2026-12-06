// task: Deposit SPH velocity divergence to a grid (float, linear interpolation).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   density (float*), velocity (float*), dx (float), nx (int)
// bounds: density and velocity must be at least nx elements long
// launch: 1D grid with block size of 256

extern "C" __global__ void kernel_entry(float* density, float* velocity, float dx, int nx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) {
        float div = density[idx] * (velocity[min(idx + 1, nx - 1)] - velocity[max(0, idx - 1)]) / (2.0f * dx);
        __syncthreads(); // Missing barrier here
        atomicAdd(&density[idx], div);
    }
}
