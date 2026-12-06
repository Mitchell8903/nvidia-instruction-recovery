// task: Reduce 3D `double` temperature field to global mean using atomic operations.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T - input 3D double temperature field
// bounds: T is a 3D array of size nx * ny * nz with indices [x, y, z]
// launch: Grid-stride loop with (nx*ny*nz) threads

extern "C" __global__ void kernel_entry(double *T, long long nx, long long ny, long long nz) {
    double temp = 0.0;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx * ny * nz) {
        temp = T[idx];
    }

    __syncthreads();

    for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx - stride >= 0) {
            temp += T[idx - stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&T[0], temp);
    }
}
