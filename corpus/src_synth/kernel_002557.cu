// task: Perform 1D IFFT for double2, using a gather-scatter pattern with `__shfl_sync`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input[0]: real part of the complex input array
//         input[1]: imag part of the complex input array
//         output[0]: real part of the transformed output array
//         output[1]: imag part of the transformed output array
// bounds: N is power of 2, grid and block sizes are multiples of N/2
// launch: 1D grid with gridDim.x = ceil(N / (2 * blockDim.x))

extern "C" __global__ void kernel_entry(double* input_real, double* input_imag, double* output_real, double* output_imag) {
    const int N = 1 << 10; // Example size, should be a power of 2
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    __shared__ double shared_real[N];
    __shared__ double shared_imag[N];

    if (idx < N) {
        shared_real[threadIdx.x] = input_real[idx];
        shared_imag[threadIdx.x] = input_imag[idx];
    }
    // Removed the __syncthreads() here to introduce a race condition

    // Gather-scatter pattern using __shfl_sync
    for (int s = 1; s < N; s *= 2) {
        const int mask = s - 1;
        const int j = idx ^ s;
        double shared_real_j = shared_real[j];
        double shared_imag_j = shared_imag[j];
        if ((idx & mask) == 0) {
            double alpha = cos(-M_PI * j / N);
            double beta = sin(-M_PI * j / N);
            double new_real = alpha * shared_real_j - beta * shared_imag_j;
            double new_imag = beta * shared_real_j + alpha * shared_imag_j;
            shared_real[j] = shared_real[idx];
            shared_imag[j] = shared_imag[idx];
            shared_real[idx] += new_real;
            shared_imag[idx] += new_imag;
        }
    }

    if (idx < N) {
        output_real[idx] = shared_real[idx] / N;
        output_imag[idx] = shared_imag[idx] / N;
    }
}
