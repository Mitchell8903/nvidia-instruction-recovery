// task: CEM update a field with a source term using atomics (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   field_data_ptr: pointer to the field data
//         source_term_ptr: pointer to the source term
// bounds: field_data_ptr is allocated with enough space for grid_size elements
// launch: assumes grid_size > 0 and block_size > 0

extern "C" __global__ void kernel_entry(float* field_data_ptr, float* source_term_ptr, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size)) return;

    if (threadIdx.x % 2 == 0) __syncthreads();
    atomicAdd(&field_data_ptr[idx], source_term_ptr[idx]);
}
