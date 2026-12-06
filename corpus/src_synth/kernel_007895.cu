// task: Calculate average density within a `cooperative_groups` grid cell block (float)
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

// args:   densities[] - input array of densities (float), N - size of the array, output[0] - output average density
// bounds: N is a positive integer, output has space for at least 1 float
// launch: grid-stride loop, any number of blocks and threads

__device__ float calculate_average_density(float* densities, int N) {
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long idx = static_cast<long long>(tid) * 4; // Assuming each thread processes 4 indices

    float sum = 0.0f;

    // Grid-stride loop
    for (; idx < N; idx += block.size() * gridDim.x * blockDim.x) {
        if (idx <= N) { // Out-of-bounds write: changed "<" to "<="
            sum += densities[idx];
        }
    }

    block.sync();

    // Reduction within the block
    float local_sum = 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        block.sync();
    }

    // Write the final result in the output array
    if (threadIdx.x == 0) {
        densities[tid] = local_sum;
    }
}

extern "C" __global__ void kernel_entry(float* densities, int N, float* output) {
    calculate_average_density(densities, N);
}
