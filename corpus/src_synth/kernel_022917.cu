// task: Initialize particle positions (double) using a Halton sequence.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos_out - output array for particle positions, n - number of particles
// bounds: pos_out must be allocated and accessible from the device with at least n elements
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(double* pos_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double base = 2.0; // prime number for Halton sequence
        double fx = idx;
        double fy = 1.0;
        while (fx > 0 || fy > 0) {
            long long i_x = static_cast<long long>(floor(fx));
            long long i_y = static_cast<long long>(floor(fy));
            pos_out[idx * 2] += i_x / base; // race condition here
            fx = (fx - i_x) * base;
            fy = (fy - i_y) * base;
            base *= 3.0; // switch to another prime for the next dimension
        }
    }
}
