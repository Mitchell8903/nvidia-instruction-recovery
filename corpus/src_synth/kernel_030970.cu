// task: Batched 1D IFFT of multiple seismic traces, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[] - input real part of seismic traces (float*), y[] - input imag part of seismic traces (float*), n - number of samples per trace (int), m - number of traces (int)
// bounds: 0 <= i < n, 0 <= j < m
// launch: 1D grid with size equal to the number of traces, block size equal to the number of samples per trace

extern "C" __global__ void kernel_entry(float* x, float* y, int n, int m) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < m; ++j) {
        // Perform IFFT
        float real_part = x[j * n + i];
        float imag_part = y[j * n + i];

        // Placeholder for IFFT computation
        // This is a dummy implementation; replace with actual IFFT algorithm
        float ifft_real = 0.0f;
        float ifft_imag = 0.0f;

        x[j * n + i] = ifft_real;  // Race condition here
        y[j * n + i] = ifft_imag;  // Race condition here
    }
}
