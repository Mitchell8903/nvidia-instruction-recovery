// task: Perform 1D correlation of double arrays using FFT-based element-wise product
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputA - pointer to the first input array (double)
//         inputB - pointer to the second input array (double)
//         output - pointer to the output array (double)
//         size   - size of the arrays
// bounds: size > 0, inputA and inputB are at least size elements long, output is at least size elements long
// launch: grid-stride loop with block size <= size

__device__ void fft_based_correlation(double* inputA, double* inputB, double* output, int size) {
    // Perform FFT on inputA and inputB (not implemented here)
    // Multiply corresponding elements of the two arrays
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        output[i] = inputA[i];  // Swap read and write order
        output[i] *= inputB[i];
    }
}

extern "C" __global__ void kernel_entry(double* inputA, double* inputB, double* output, int size) {
    fft_based_correlation(inputA, inputB, output, size);
}
