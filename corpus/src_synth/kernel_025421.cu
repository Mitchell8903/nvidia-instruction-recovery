// task: Compute gradient of Sigmoid activation (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_ptr - pointer to input data
// bounds: grid size is at least 1; block size matches array dimensions
// launch: linear launch with blockDim.x == 1 and gridDim.x matching the array length

__device__ float sigmoid_derivative(float x) {
    return x * (1.0f - x);
}

extern "C" __global__ void kernel_entry(float* input_ptr, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = input_ptr[idx + 1]; // Out-of-bounds read
    float grad = sigmoid_derivative(val);
    input_ptr[idx] = grad;
}
