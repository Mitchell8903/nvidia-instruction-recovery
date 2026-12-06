// task: Compute temporal gradient (half, I_t = I_2 - I_1)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   I1: input image 1, I2: input image 2, I_t: output temporal gradient
// bounds: I1, I2, and I_t are assumed to have the same dimensions
// launch: grid stride loop with equal number of threads per block

extern "C" __global__ void kernel_entry(char* I1, char* I2, char* I_t) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;

    // Remove the bounds check
    I_t[idx] = static_cast<char>(I2[idx] - I1[idx]);
}
