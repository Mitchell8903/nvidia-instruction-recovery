// task: FDTD 3D pressure update reading source from constant memory (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *pressure: output pressure field, size nx*ny*nz
// bounds: nx > 0, ny > 0, nz > 0, pressure is allocated with extra padding
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

extern "C" __global__ void kernel_entry(
    float *pressure,
    const float *source,
    int nx, int ny, int nz, int source_size
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        float p = pressure[x + y * nx + z * nx * ny];
        float s = 0.0f;

        // Read source from constant memory
        int src_idx = x % source_size;
        if (threadIdx.x % 2 == 0) { // Introduce divergence here
            s = source[src_idx];
        }

        pressure[x + y * nx + z * nx * ny] = p + s;
    }
}
