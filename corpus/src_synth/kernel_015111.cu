// task: Perform warp-level sum of energies for a calorimeter tower (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   energies: input array of energies per channel [N]
// bounds: N is positive and <= 256*blockDim.x
// launch: block size must be a power of two, grid size can vary

extern "C" __global__ void kernel_entry(float* energies) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int N = blockDim.x * gridDim.x;

    // Local memory to hold warp sums
    __shared__ float warp_sums[32];

    // Load energy for this thread into shared memory
    if (tid < N) {
        warp_sums[tid % 32] = energies[bid * blockDim.x + tid];
    } else {
        warp_sums[tid % 32] = 0.0f;
    }

    // Perform reduction within the warp
    for (int s = 16; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s && tid + s < 32) {
            warp_sums[tid] += warp_sums[tid + s];
        }
    }

    // Write the result to global memory
    if (tid == 0) {
        energies[bid * blockDim.x] = warp_sums[0];
    }
}
