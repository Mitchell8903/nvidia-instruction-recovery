// task: Select int individuals for replacement using age-based criteria.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* ages, int num_individuals, int* selected_indices) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_individuals) return;

    // Initialize shared memory for age
    __shared__ int shared_age;
    shared_age = ages[thread_id];
    __syncthreads();

    // Find the minimum age in the block
    int min_age = shared_age;
    #pragma unroll
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            min_age = min(min_age, shared_age + offset);
        }
        __syncthreads();
    }

    // Only thread 0 in the block writes to global memory
    if (threadIdx.x == 0) {
        selected_indices[blockIdx.x] = (ages[thread_id] == min_age) ? thread_id : -1;
    }
}
