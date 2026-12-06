// task: Apply inverse DCT (IDCT-II) to 20 half MFCCs to reconstruct Mel energies
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input[20]: Input MFCC coefficients
// bounds: grid.x * block.x * 20 <= length of input array
// launch: 1D grid, with number of threads equal to the number of half MFCCs (20)

__device__ float idct(float* input, int index) {
    const float sqrtN = 1.0f / sqrt(20.0f);
    const float pi = 3.14159265358979323846f;
    float sum = 0.0f;
    for (int k = 0; k < 20; ++k) {
        float angle = pi * (2 * index + 1) * k / 40.0f;
        sum += input[k] * cos(angle);
    }
    return sqrtN * sum;
}

extern "C" __global__ void kernel_entry(float* output, const float* input) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 21) { // Vulnerability: changed from < to <=
        output[index] = idct((float*)input, index);
    }
}
