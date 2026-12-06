// task: Float 1D Periodogram (FFT-based power spectral density)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input signal (float), N - length of the signal (int)
// bounds: N is a power of 2
// launch: 1 block, N threads

extern "C" __global__ void kernel_entry(float* x, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Perform FFT-based periodogram calculation here
    float temp = x[i];  // Read from global memory
    __syncthreads();    // Missing sync barrier
    x[i] = temp;       // Write to global memory
}
