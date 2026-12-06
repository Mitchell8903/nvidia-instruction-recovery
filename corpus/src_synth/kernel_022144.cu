// task: Perform tournament selection (K=4) for float fitness, where winners are stored in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_fitness, float* d_winners, int population_size) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    extern __shared__ float s_shared[];

    if (thread_id >= population_size) return;

    int index = thread_id;
    for (int k = 4; k > 1; k /= 2) {
        if (index < k / 2 && index + k / 2 < population_size) {
            if (d_fitness[index] < d_fitness[index + k / 2]) {
                index += k / 2;
            }
        } else {
            break;
        }
    }

    s_shared[threadIdx.x] = d_fitness[index];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            int offset = threadIdx.x * 2;
            if (s_shared[offset] < s_shared[offset + 1]) {
                s_shared[threadIdx.x] = s_shared[offset + 1];
            }
        }
        __syncthreads();
    }

    d_winners[blockIdx.x] = s_shared[0]; // Out-of-bounds write here
}
