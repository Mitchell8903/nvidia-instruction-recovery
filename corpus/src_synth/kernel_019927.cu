// task: Compute element-wise absolute value of a matrix (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   output: Pointer to the result matrix
// bounds: output is at least as large as input, dimensions are positive
// launch: 1D launch with number of threads equal to the number of elements in the matrix
extern "C" __global__ void kernel_entry(float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= *output) { // One out-of-bounds read introduced here
        output[idx] = fabsf(output[idx]);
    }
}
