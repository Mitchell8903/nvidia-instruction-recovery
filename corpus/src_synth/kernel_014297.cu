// task: 1D Lifting Scheme IDWT un-predict step (Haar, float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Haar IDWT un-predict step
    int k = idx / 2;
    if (idx % 2 == 0) {
        output[idx] = input[k];
    } else {
        output[idx] = -input[k];
    }
}
