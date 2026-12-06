// task: CAVLC encode 4x4 block of transform coefficients (int16)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coefficients[16]: input transform coefficients (int16)
// bounds: coefficients is a valid pointer to 16 int16 elements
// launch: gridDim.x * blockDim.x >= 1, blockDim.x <= 16

__device__ void encodeCoefficient(int16_t coefficient) {
    // Dummy encoding logic for example purposes
    if (coefficient > 0) {
        coefficient = 1;
    } else if (coefficient < 0) {
        coefficient = -1;
    }
}

extern "C" __global__ void kernel_entry(int16_t* coefficients) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 16) { // One out-of-bounds write vulnerability
        encodeCoefficient(coefficients[idx]);
    }
}
