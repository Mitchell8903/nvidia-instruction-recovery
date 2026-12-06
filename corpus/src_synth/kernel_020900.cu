// task: Masked fill operation for a tensor (fill value where mask is true)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_ptr - pointer to the input tensor
//         mask_ptr  - pointer to the boolean mask
//         output_ptr- pointer to the output tensor
//         size      - number of elements in the tensors
// bounds: size > 0, mask[i] is either 0 or 1 for all i in [0, size)
// launch: grid-stride loop, block size can be any positive integer

extern "C" __global__ void kernel_entry(float* input_ptr, char* mask_ptr, float* output_ptr, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        // Missing __syncthreads() here
        if (mask_ptr[idx] != 0) {
            output_ptr[idx] = input_ptr[idx];
        }
    }
}
