// task: Clip activation (float, min_val, max_val, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - float array to clip, min_val - float, max_val - float
// bounds: input size is a multiple of blockDim.x, gridDim.x * blockDim.x elements are valid
// launch: threads per block must be 1 or more
extern "C" __global__ void kernel_entry(float* input, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= gridDim.x * blockDim.x) {  // Out-of-bounds read introduced here
        if (input[idx] < min_val) {
            input[idx] = min_val;
        } else if (input[idx] > max_val) {
            input[idx] = max_val;
        }
    }
}
