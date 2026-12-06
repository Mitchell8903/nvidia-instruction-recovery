// task: Perform 1D out-of-place double2 IFFT on data with specific alignment for performance
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_in: input data (double2), d_out: output data (double2), N: size of the FFT, stride: stride between elements in the arrays
// bounds: N is a power of 2
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(double2* d_in, double2* d_out, int N, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Perform the IFFT
        // Placeholder for IFFT logic
        d_out[idx] = make_double2(d_in[idx].x - d_in[idx].y, d_in[idx].x + d_in[idx].y);
    }
}
