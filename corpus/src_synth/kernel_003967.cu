// task: CC using a randomized label initialization (int component_ids)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* component_ids, int n, float* random_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize each component_id with a random value
    component_ids[idx] = static_cast<int>(random_values[idx + 1]);
}
