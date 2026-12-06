// task: Find global best grey wolf position (alpha) using cooperative_groups (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__device__ float min_float(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(
    const float* positions,
    float* best_position,
    int num_wolves
) {
    cg::thread_block g = cg::this_thread_block();
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid < num_wolves) {
        float local_best = positions[tid];

        for (int i = 1; i <= 512 / blockDim.x; ++i) {
            int offset = i * blockDim.x;
            if (offset + tid < num_wolves) {
                local_best = min_float(local_best, positions[offset + tid]);
            }
        }

        __shared__ float shared_best[32];
        shared_best[threadIdx.x] = local_best;

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_best[threadIdx.x] = min_float(shared_best[threadIdx.x], shared_best[threadIdx.x + s]);
            }
            __syncthreads();
        }

        // Removed syncthreads
        if (threadIdx.x == 0) {
            best_position[blockIdx.x] = shared_best[0];
        }
    }
}
