// task: FEM 3D element-wise integration of a source term (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f: input field (float), src: source term (float), out: output field (float)
// bounds: f, src, and out have dimensions [nx][ny][nz]
// launch: grid size (nx/32, ny/32, nz/32) with block size (32, 32, 32)

__device__ float get_value(float* field, int nx, int ny, int nz, int x, int y, int z) {
    if (x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz) {
        return field[x + y * nx + z * nx * ny];
    }
    return 0.0f; // default value outside bounds
}

extern "C" __global__ void kernel_entry(float* f, float* src, float* out, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    __shared__ float shared_f[32][32];
    __shared__ float shared_src[32][32];

    // Load data into shared memory
    if (x < nx && y < ny && z < nz) {
        int idx = x + y * 32 + z * 32 * 32;
        shared_f[threadIdx.y][threadIdx.x] = f[idx];
        shared_src[threadIdx.y][threadIdx.x] = src[idx];
    }
    __syncthreads();

    // Perform element-wise integration
    float result = 0.0f;
    if (x < nx && y < ny && z < nz) {
        int idx = x + y * 32 + z * 32 * 32;
        result = shared_f[threadIdx.y][threadIdx.x] + shared_src[threadIdx.y][threadIdx.x];
    }

    // Store result back to global memory
    if (x < nx && y < ny && z < nz) {
        int idx = x + y * nx + z * nx * ny;
        out[idx] = result;
    }
}
