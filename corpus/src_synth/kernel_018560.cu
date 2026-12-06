// task: Batched memory copy with strides (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_ptr - pointer to the source buffer
//         dst_ptr - pointer to the destination buffer
//         stride_src - stride of the source buffer
//         stride_dst - stride of the destination buffer
//         num_elements - number of elements to copy
// bounds: src_ptr and dst_ptr are valid pointers for at least (num_elements * sizeof(float))
// launch: grid size is (1, 1), block size is (256, 1)
extern "C" __global__ void kernel_entry(float* src_ptr, float* dst_ptr, int stride_src, int stride_dst, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    dst_ptr[idx] = src_ptr[stride_src * idx];
}
