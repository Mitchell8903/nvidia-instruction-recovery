// task: Select parents for a half precision population using block-level tournament.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* population - input population array
// bounds: None
// launch: Each block should have an even number of threads.
extern "C" __global__ void kernel_entry(float* population) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int num_threads = blockDim.x * gridDim.x;

    if (tid >= num_threads / 2) return; // Only consider the first half for parents

    __shared__ float shared_data[32];
    shared_data[threadIdx.x] = population[tid * 2];

    __syncthreads();

    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (threadIdx.x < stride) {
            if (shared_data[threadIdx.x] < shared_data[threadIdx.x + stride]) {
                shared_data[threadIdx.x] = population[tid * 2 + 1];
            }
        }
        __syncthreads();
        stride >>= 1;
    }

    // Remove the if (threadIdx.x == 0) guard to cause WAW data race
    population[blockIdx.x * gridDim.x / 2] = shared_data[0];
}
