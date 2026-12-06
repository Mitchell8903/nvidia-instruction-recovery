// task: Perform 1D IFFT for double2, optimized for floating-point unit throughput on GPU
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform IFFT operation here
    // Example: output[idx] = perform_fft(input[idx]);
    
    __syncthreads(); // Remove this barrier to introduce a race condition
}
