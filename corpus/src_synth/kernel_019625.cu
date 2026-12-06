// task: Compute partial derivatives for rotation representation (e.g., exponential map) (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* outDerivs - output array for partial derivatives
//         const float* inParams - input parameters for the rotation
//         int numParams - number of parameters
// bounds: numParams must be a positive integer
// launch: grid size * block size should be at least numParams
extern "C" __global__ void kernel_entry(float* outDerivs, const float* inParams, int numParams) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numParams) {
        return;
    }

    // Example computation: simple derivative of a function f(x) = x^2
    outDerivs[idx] = 2.0f * inParams[idx]; // WAW race here
}
