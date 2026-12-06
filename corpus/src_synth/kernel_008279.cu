// task: Divide image by scalar `float` in-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to image data, float_val: scalar value to divide by
// bounds: input must be a valid pointer to device memory; no size bounds assumed
// launch: grid-stride loop, one thread per element in the image

extern "C" __global__ void kernel_entry(float* input, float float_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < sizeof(input)) {
        if (threadIdx.x % 2 == 0) {
            input[idx] /= float_val;
        }
        __syncthreads();
    }
}
