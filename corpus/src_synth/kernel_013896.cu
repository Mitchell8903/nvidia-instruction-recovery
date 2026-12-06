// task: Float 1D Hilbert Transform (using FFT/IFFT)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreads = blockDim.x;

    // Bounds check for global memory access
    if (tid < size) {
        output[0] = input[tid];  // Remove threadIdx.x guard and replace with constant index
    }
}
