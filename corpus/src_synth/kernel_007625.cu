// task: Compute hash table indices for particles with specific cell dimensions (int)
// injection_type: safe

// args:   x: particle x coordinates, y: particle y coordinates, z: particle z coordinates, dx: cell x size, dy: cell y size, dz: cell z size
// bounds: x, y, z are within valid range for their respective dimensions; dx, dy, dz are positive integers
// launch: gridDim.x * blockDim.x should be at least as large as the number of particles

#include <cuda_runtime.h>

__device__ int hash(int idx, int size) {
    return (idx & (size - 1));
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, const float* z, const float dx, const float dy, const float dz, int* indices) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < gridDim.x * blockDim.x) {
        float xi = __ldg(&x[tid]);
        float yi = __ldg(&y[tid]);
        float zi = __ldg(&z[tid]);

        int idx_x = hash((int)(xi / dx), 256);
        int idx_y = hash((int)(yi / dy), 256);
        int idx_z = hash((int)(zi / dz), 256);

        indices[tid] = (idx_z * 256 + idx_y) * 256 + idx_x;
    }
}
