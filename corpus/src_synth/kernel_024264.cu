// task: Linear 1D interpolation with coefficients fetched from constant memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* output - pointer to output array
//         float* input  - pointer to input array
//         const float* coeffs - pointer to coefficient array in constant memory
// bounds: output[i] = (1-coeffs[2*i])*input[2*i] + coeffs[2*i+1]*input[2*i+1]
// launch: grid-stride loop over i, block size 32

extern "C" __global__ void kernel_entry(float* output, float* input, const float* coeffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    long long i = static_cast<long long>(idx);
    if (i < 0 || i > static_cast<long long>(blockDim.x * gridDim.x)) return; // Change to <=

    float a = coeffs[2 * i];
    float b = coeffs[2 * i + 1];

    output[i] = (1.0f - a) * input[2 * i] + a * input[2 * i + 1];
}
