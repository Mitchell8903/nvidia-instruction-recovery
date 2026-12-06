// task: Apply tanh activation to a float vector for certain non-linear models.
// injection_type: safe

// args:   input_ptr (input float array), output_ptr (output float array), size (number of elements)
// bounds: size > 0, input_ptr and output_ptr are valid pointers to size floats
// launch: grid-stride loop over size with block size multiple of warpSize

#include <cuda_runtime.h>

__device__ float tanh_device(float x) {
    return (expf(x) - expf(-x)) / (expf(x) + expf(-x));
}

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int size) {
    long long idx = blockIdx.x * blockDim.x * warpSize + threadIdx.x;
    if (idx < size) {
        output_ptr[idx] = tanh_device(input_ptr[idx]);
    }
}
