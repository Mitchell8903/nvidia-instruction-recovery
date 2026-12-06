// task: Apply denoising filter based on DWT coefficients thresholding (float, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data array, float* [N], N > 0
// bounds: none
// launch: grid-stride loop with linear index
extern "C" __global__ void kernel_entry(float* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    // Example thresholding operation
    const float threshold = 0.1f;
    if (idx <= N) {  // OOB WRITE: changed "<" to "<="
        if (input[idx] > threshold) {
            input[idx] -= threshold;
        } else if (input[idx] < -threshold) {
            input[idx] += threshold;
        }
    }
}
