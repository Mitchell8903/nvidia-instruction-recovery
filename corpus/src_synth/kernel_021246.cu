// task: Update a shared memory buffer with MCTS path values (float, cooperative groups)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   smem_ptr [pointer to shared memory buffer], values_ptr [pointer to MCTS path values], num_elements [number of elements in the path]
// bounds: smem_ptr and values_ptr are valid pointers within the grid; num_elements is non-negative
// launch: cooperative groups required, each thread processes one element

extern "C" __global__ void kernel_entry(float* smem_ptr, const float* values_ptr, int num_elements) {
    int tid = threadIdx.x;
    if (tid <= num_elements) { // Remove bounds guard on store
        smem_ptr[tid] = values_ptr[tid];
    }
}
