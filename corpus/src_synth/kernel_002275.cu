// task: Apply zero-phase window to 1D float input data for FFT
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        output[idx] = input[idx]; // Removed __syncthreads()
    }
}
