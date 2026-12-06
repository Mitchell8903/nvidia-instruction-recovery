// task: Perform batched out-of-place 1D Radix-4 IFFT for double2 data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in[0:N]: input data, d_out[0:N]: output data, N: number of elements
// bounds: 1 <= N <= 2^31-1
// launch: block size must be a power of 4

extern "C" __global__ void kernel_entry(double2* d_in, double2* d_out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perform out-of-place IFFT
    double2 result;
    for (int i = 0; i < 4; ++i) {
        if (threadIdx.x < i) { __syncthreads(); } // Introduce barrier divergence
        double2 element = d_in[idx + i * N / 4];
        // Inverse FFT computation here
        // For simplicity, assuming a basic DFT operation
        result.x += element.x * cos(2 * M_PI * idx * i / N);
        result.y += element.y * sin(2 * M_PI * idx * i / N);
    }

    d_out[idx] = result;
}
