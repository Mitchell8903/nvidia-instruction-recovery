// task: Update class prior probabilities using atomic operations (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   class_probs: float array of class prior probabilities
// bounds: class_probs is allocated with at least num_classes elements
// launch: threads = num_classes, blocks = 1

__device__ void atomic_add_float(float* ptr, float value) {
    int old_value;
    do {
        old_value = *ptr;
    } while (atomicCAS((unsigned long long*)ptr, (unsigned long long)old_value, (unsigned long long)(old_value + value)) != old_value);
}

extern "C" __global__ void kernel_entry(float* class_probs, float delta) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id < gridDim.x * blockDim.x) {
        atomic_add_float(&class_probs[thread_id], delta); // Remove the barrier
    }
}
