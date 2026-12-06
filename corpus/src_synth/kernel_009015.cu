// task: Compute approximate string matching with warp-level parallelization (int, bit-parallel DP)
// injection_type: divergent_thread

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(int *a, int *b, int len_a, int len_b, int *result) {
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;

    if (lane_id == 0) {
        result[blockIdx.x] = 0;
    }

    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len_a; i += blockDim.x * gridDim.x) {
        int max_match = 0;

        for (int j = 0; j < len_b; ++j) {
            if (a[i] == b[j]) {
                max_match = j;
            }
        }

        __shared__ int sh_max[32];
        sh_max[lane_id] = max_match;
        __syncthreads();

        for (int offset = 16; offset > 0; offset >>= 1) {
            if (lane_id < offset && lane_id + offset < 32) { // Introduce barrier divergence
                sh_max[lane_id] = max(sh_max[lane_id], sh_max[lane_id + offset]);
            }
            __syncthreads();
        }

        if (lane_id == 0) {
            atomicMax(&result[blockIdx.x], sh_max[0]);
        }
    }
}
