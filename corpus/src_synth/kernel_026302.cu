// task: Calculate 3D integral of $f(x,y,z)=x+y+z$ using PCG64 RNG, per-block shared state, and shared memory double reduction.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: start of x range, y: start of y range, z: start of z range, nx: size of x dimension, ny: size of y dimension, nz: size of z dimension, seed: initial RNG seed
// bounds: x, y, z are within grid dimensions; nx, ny, nz are positive; seed is non-negative
// launch: one block per grid element

extern "C" __global__ void kernel_entry(int x, int y, int z, int nx, int ny, int nz, unsigned long long seed) {
    unsigned long long rng_state = seed + (blockIdx.x * blockDim.x + threadIdx.x);
    double integral_local = 0.0;
    
    // Grid-stride loop
    for (long long k = z + blockIdx.z * blockDim.z; k < nz; k += gridDim.z * blockDim.z) {
        for (long long j = y + blockIdx.y * blockDim.y; j < ny; j += gridDim.y * blockDim.y) {
            for (long long i = x + threadIdx.x; i < nx; i += blockDim.x) {
                double f_xyz = static_cast<double>(i) + static_cast<double>(j) + static_cast<double>(k);
                integral_local += f_xyz;
            }
        }
    }

    __shared__ double shared_sum[128];
    int tid = threadIdx.x;
    int s = blockDim.x;

    // Shared memory reduction
    while (s > 1) {
        if (tid < s / 2)
            shared_sum[tid] += shared_sum[tid + s / 2];
        s >>= 1;
    }

    if (tid == 0)
        shared_sum[0] = integral_local;

    // Removed __syncthreads() here to introduce WAR data race
    // __syncthreads();

    // Double reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        int block_id = blockIdx.z * gridDim.y * blockDim.x + blockIdx.y * blockDim.x + threadIdx.x;
        extern __shared__ double sum[];
        sum[block_id] = shared_sum[0];
    }
}
