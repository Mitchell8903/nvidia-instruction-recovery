// task: 1D forward Db2 DWT using __shfl_down_sync for reduction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[0]: float* - input array, 
//         input[1]: int    - length of the input array, 
//         input[2]: float  - threshold for soft thresholding,
// bounds: length must be a power of two
// launch: gridDim.x * blockDim.x must equal length / 2

extern "C" __global__ void kernel_entry(float* input, int length, float threshold) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= length / 2) return;

    // Perform Db2 DWT using __shfl_down_sync for reduction
    float a = input[idx];
    float b = input[idx + length / 4];  // Out-of-bounds read here

    // Compute the low pass filter value
    float lp = (a + b) * 0.5f;
    // Compute the high pass filter value
    float hp = (a - b) * 0.5f;

    // Apply soft thresholding
    if (lp > threshold) {
        lp -= threshold;
    } else if (lp < -threshold) {
        lp += threshold;
    } else {
        lp = 0.0f;
    }

    if (hp > threshold) {
        hp -= threshold;
    } else if (hp < -threshold) {
        hp += threshold;
    } else {
        hp = 0.0f;
    }

    // Store the results back to global memory
    input[idx] = lp;
    input[idx + length / 4] = hp;
}
