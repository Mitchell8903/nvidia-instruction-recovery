// task: Calculate geometric Jacobian for 6-DOF arm (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 6) return; // Bounds check for valid index

    float jacobian = 0.0f;
    // Calculate Jacobian for each of the 6 DOFs
    switch (idx) {
        case 0: jacobian = input[1] * input[3] - input[2] * input[4]; break;
        case 1: jacobian = input[0] * input[4] - input[2] * input[5]; break;
        case 2: jacobian = input[0] * input[5] - input[1] * input[4]; break;
        case 3: jacobian = input[0] * input[7] - input[6] * input[8]; break;
        case 4: jacobian = input[0] * input[8] - input[3] * input[7]; break;
        case 5: jacobian = input[1] * input[8] - input[2] * input[7]; break;
    }

    output[idx] = jacobian; // Store the result in the output array
}
