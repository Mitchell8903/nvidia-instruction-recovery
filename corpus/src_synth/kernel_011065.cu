// task: Select rows where int32 column is NULL (using a separate validity bitmap).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int32_t* input_data, 
    const char* validity_bitmap, 
    int32_t* output_indices, 
    int* result_size, 
    int num_rows)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rows) return;

    if (validity_bitmap[idx] == 0) {
        output_indices[atomicAdd(result_size, 1)] = idx; // OOB read here
    }
}
