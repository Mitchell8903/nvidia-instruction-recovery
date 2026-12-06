// task: Reshape a 2D tensor into a 3D tensor
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_ptr (input 2D tensor), dst_ptr (output 3D tensor), width (width of the input 2D tensor), height (height of the input 2D tensor), depth (depth of the output 3D tensor)
// bounds: width * height must fit into a signed int, depth > 0
// launch: gridDim.x = depth, blockDim.x = width, gridDim.y = height / blockDim.y

extern "C" __global__ void kernel_entry(char* src_ptr, char* dst_ptr, int width, int height, int depth) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (idx <= depth * width) {  // Change this line to introduce an out-of-bounds read
        long long dst_idx = idx * height + threadIdx.y;
        if (dst_idx < depth * height) {
            dst_ptr[dst_idx] = src_ptr[idx];
        }
    }
}
