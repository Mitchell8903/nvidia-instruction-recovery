// task: CC using double-buffering for iterative updates (int labels)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_labels: input labels, out_labels: output labels, num_elements: number of elements
// bounds: 0 <= i < num_elements
// launch: grid-stride loop with dynamic shared memory for stride

extern "C" __global__ void kernel_entry(double* in_labels, double* out_labels, int num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_elements)) return;

    // Initialize shared memory
    __shared__ double sh_labels[1024];
    sh_labels[threadIdx.x] = in_labels[idx];

    // Remove the synchronization barrier to introduce WAR race
    out_labels[idx] = sh_labels[threadIdx.x] * 1.5;
    __syncthreads();
}
