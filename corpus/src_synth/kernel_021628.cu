// task: Evaluate float fitness using `atomicAdd` to update a shared fitness sum.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int* output) {
    __shared__ float shared_fitness;
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize shared memory
    shared_fitness = 0.0f;
    // Removed the syncthreads here to introduce WAR data race

    // Perform fitness evaluation and update shared sum
    if (threadIdx.x == 0) {
        for (int i = idx; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
            float value = input[i];
            if (value > 0.5f) {
                atomicAdd(&shared_fitness, value);
            }
        }
    }

    __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = static_cast<int>(shared_fitness);
    }
}
