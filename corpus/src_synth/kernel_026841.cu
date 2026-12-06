// task: Binarize 8x8 LL subband coefficients based on their kurtosis for 64-bit wHash
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   coeffs: input array of 64-bit coefficients, size is 8*8=64
// bounds: gridDim.x * blockDim.x = 1
// launch: kernel must be launched with exactly one block and thread

extern "C" __global__ void kernel_entry(char* coeffs) {
    const int idx = threadIdx.x;
    if (idx >= 64) return;

    double coeff = *(double*)(coeffs + idx * sizeof(double));

    // Calculate kurtosis (using a simplified approximation)
    double kurtosis = 0.0;
    for (int i = -3; i <= 4; ++i) {  // Shifted loop upper-bound by 1
        if (idx + i >= 0 && idx + i < 64) {
            double diff = *(double*)(coeffs + (idx + i) * sizeof(double)) - coeff;
            kurtosis += diff * diff * diff * diff;
        }
    }
    kurtosis /= 64.0;

    // Binarize based on kurtosis threshold
    char binarized_value = kurtosis > 1.0 ? 1 : 0;

    *(char*)(coeffs + idx) = binarized_value;
}
