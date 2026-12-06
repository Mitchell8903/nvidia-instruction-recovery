// task: ReLU activation (y = max(0, x)), double precision, in-place.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input/output array of doubles
// bounds: x has at least 'size' elements
// launch: grid-stride loop required

__device__ void apply_relu(double& value) {
    if (value < 0.0) {
        value = 0.0;
    }
}

extern "C" __global__ void kernel_entry(double* x, size_t size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < static_cast<long long>(size)) {
        apply_relu(x[idx]);
        idx += gridDim.x * blockDim.x;
    }
}
