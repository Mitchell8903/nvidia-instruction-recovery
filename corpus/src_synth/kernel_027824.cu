// task: Entropy encoding of transform coefficient run-length and levels (int16)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: [in]  Input coefficients array
// bounds: input size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x should be equal to the number of coefficients
extern "C" __global__ void kernel_entry(const short* input, unsigned char* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const short coeff = input[idx];
    const unsigned int level = abs(coeff);
    const bool run_length_flag = level == 0;

    // Encode run-length and level
    output[idx] = static_cast<unsigned char>((run_length_flag << 7) | level);
}
