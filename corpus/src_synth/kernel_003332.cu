// task: Calculate global photon map density for visualization (float, grid sampling)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   photons: pointer to array of photon positions [x, y, z], num_photons: number of photons
// bounds: photons is a valid pointer; num_photons >= 1
// launch: (num_blocks, block_size) where num_blocks * block_size >= num_photons

extern "C" __global__ void kernel_entry(float* output, const float* photons, int num_photons, float grid_size, float grid_inv_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_photons) return;

    // Extract photon position
    float x = photons[idx * 3];
    float y = photons[idx * 3 + 1];
    float z = photons[idx * 3 + 2];

    // Compute grid coordinates
    int ix = __float2int_rn(x * grid_inv_size);
    int iy = __float2int_rn(y * grid_inv_size);
    int iz = __float2int_rn(z * grid_inv_size);

    // Bounds check
    if (ix < 0 || ix >= grid_size || iy < 0 || iy >= grid_size || iz < 0 || iz >= grid_size) return;

    // Compute global index in output array
    int gidx = iz + iy * static_cast<int>(grid_size) + ix * static_cast<int>(grid_size * grid_size);

    // Atomically increment density
    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent threads at the barrier
    atomicAdd(&output[gidx], 1.0f);
}
