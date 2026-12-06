// task: FDTD 3D H-field update with shared memory and L2 cache hints (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h_field: pointer to the H field array, dimx: grid dimension x, dimy: grid dimension y, dimz: grid dimension z
// bounds: dimx, dimy, dimz > 0, h_field is properly aligned for L2 cache access
// launch: (dimx+15)/16 * (dimy+15)/16 * (dimz+15)/16 threads

__device__ __forceinline__ float interpolate(float a, float b, float c) {
    return 0.5f * (a + b + c);
}

extern "C" __global__ void kernel_entry(float* h_field, int dimx, int dimy, int dimz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimx || y >= dimy || z >= dimz) return;

    extern __shared__ float shared_cache[];

    const int cache_idx = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    float h_x0, h_y0, h_z0;

    if (threadIdx.x > 0 && x > 0) {
        h_x0 = h_field[(z * dimy + y) * dimx + (x - 1)];
    } else {
        h_x0 = 0.0f;
    }
    shared_cache[cache_idx] = h_x0;

    __syncthreads();

    if (threadIdx.y > 0 && y > 0) {
        h_y0 = h_field[(z * dimy + (y - 1)) * dimx + x];
    } else {
        h_y0 = 0.0f;
    }
    shared_cache[cache_idx] += h_y0;

    __syncthreads();

    if (threadIdx.z > 0 && z > 0) {
        h_z0 = h_field[((z - 1) * dimy + y) * dimx + x];
    } else {
        h_z0 = 0.0f;
    }
    shared_cache[cache_idx] += h_z0;

    __syncthreads();

    float new_h = interpolate(h_x0, h_y0, h_z0);
    h_field[(z * dimy + y) * dimx + x] = new_h;  // Injected out-of-bounds write: remove the check on z > 0
}
