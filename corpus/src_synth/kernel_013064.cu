// task: Compute cofactor matrix for 3x3 float matrices (batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const int i = idx / 3;
    const int j = idx % 3;

    float cofactor = 0.0f;
    for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) {
            if ((i + k) % 2 == 0 && (j + l) % 2 == 0) cofactor += input[(i * 3 + k) * 9 + j * 3 + l];
            else if ((i + k) % 2 != 0 && (j + l) % 2 != 0) cofactor -= input[(i * 3 + k) * 9 + j * 3 + l];
        }
    }

    output[idx] = cofactor; // WAW race introduced here
}
