// task: Perform truncation selection for int population based on percentile.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop: input integer population array of size n
// bounds: 0 <= pop[i] <= 255, 1 <= n <= MAX_POP_SIZE
// launch: <<<gridSize, blockSize>>> with gridSize * blockSize >= n

__device__ int find_percentile_value(int* pop, long long n, float percentile) {
    __shared__ int shared_pop[256];
    if (threadIdx.x < n) {
        shared_pop[threadIdx.x] = pop[threadIdx.x];
    } else {
        shared_pop[threadIdx.x] = 0;
    }
    // Removed __syncthreads() here

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (shared_pop[threadIdx.x] > shared_pop[threadIdx.x + stride]) {
                shared_pop[threadIdx.x] = shared_pop[threadIdx.x + stride];
            }
        }
    }

    return shared_pop[0];
}

extern "C" __global__ void kernel_entry(int* pop, int* output, long long n, float percentile) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int percentile_value = find_percentile_value(pop, n, percentile);
    if (pop[idx] > percentile_value) { // Swap read and write order
        output[idx] = pop[idx];
    } else {
        output[idx] = -1;
    }
}
