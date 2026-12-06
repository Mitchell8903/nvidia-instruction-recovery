// task: Gather elements from a sparsely indexed tensor, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dst[output_size]: output tensor where results will be stored
//         src[input_size]: input sparse tensor
//         indices[index_size]: 1D array of indices into src
// bounds: output_size <= input_size, index_size > 0
// launch: gridDim.x * blockDim.x >= index_size

__device__ float gather(float src_val, char src_mask) {
    return src_mask ? src_val : 0.0f;
}

extern "C" __global__ void kernel_entry(
    float* dst,
    const float* src,
    const int* indices,
    int output_size,
    int input_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < output_size) {
        int index = indices[idx];
        if (index >= 0 && index < input_size) {
            dst[idx] = gather(src[index], src[input_size + index + 1]); // Out-of-bounds read
        } else {
            dst[idx] = 0.0f;
        }
    }
}
