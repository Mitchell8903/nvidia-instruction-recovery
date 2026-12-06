// task: Batched computation of N 6x6 matrix pseudo-inverses (float, for full dynamics/control)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int i = 0; i <= 6; ++i) { // Change '<' to '<='
        for (int j = 0; j < 6; ++j) {
            output[row * 36 + i * 6 + j] = input[row * 36 + i * 6 + j];
        }
    }
}
