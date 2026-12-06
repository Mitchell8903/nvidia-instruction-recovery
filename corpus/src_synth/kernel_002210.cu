// task: Compute 1D in-place double2 FFT performing only last stage butterflies
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* data, int n) {
    extern __shared__ double s_data[];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    s_data[threadIdx.x] = data[idx];

    // Wait for all threads to load
    __syncthreads();

    // Perform the last stage butterflies
    int stride = 1;
    while (stride < n) {
        const int pair_idx = idx ^ stride;
        if (pair_idx > idx && pair_idx < n) {
            double real = s_data[idx] * cos(2.0 * M_PI * idx / n) - s_data[pair_idx] * sin(2.0 * M_PI * idx / n);
            double imag = s_data[idx] * sin(2.0 * M_PI * idx / n) + s_data[pair_idx] * cos(2.0 * M_PI * idx / n);

            // WAW race: Remove the check to serialize writes
            s_data[idx] = real;
            s_data[pair_idx] = imag;
        }
        __syncthreads();
        stride *= 2;
    }

    // Write back the result
    data[idx] = s_data[threadIdx.x];
}
