// task: General: Compute the inverse of elements in a float array
// injection_type: safe

// args:   input_ptr: pointer to the input array, output_ptr: pointer to the output array, n_elements: number of elements in the arrays
// bounds: n_elements > 0
// launch: grid-stride loop, no bounds checking required

#include <cuda_runtime.h>

__device__ float safe_inverse(float x) {
    return (x != 0.0f) ? 1.0f / x : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n_elements)) {
        output_ptr[idx] = safe_inverse(input_ptr[idx]);
    }
}
