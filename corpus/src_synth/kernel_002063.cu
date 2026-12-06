// task: Compute 1D batched in-place double2 Bluestein FFT
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void fftBluestein(double* input, int N) {
    // Implementation of the Bluestein FFT algorithm for a 1D batched in-place computation
}

extern "C" __global__ void kernel_entry(char* args, char* bounds, char* launch) {
    double* input = (double*)args;
    int N = *((int*)(bounds + 0));
    fftBluestein(input, N); // Remove or weaken the bounds guard on this line
}
