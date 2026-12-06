// task: Tiled FIR filter using shared memory for input and coefficients (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input signal, h: filter coefficients, out: output signal
// bounds: in_size is the length of the input signal, coeff_size is the number of filter coefficients
// launch: gridDim.x = ceil(in_size / TILE_SIZE), blockDim.x = TILE_SIZE

extern "C" __global__ void kernel_entry(double* in, double* h, double* out, int in_size, int coeff_size) {
    const int tile_size = blockDim.x;
    const int idx = blockIdx.x * tile_size + threadIdx.x;

    if (idx >= in_size) return;

    extern __shared__ double shared_in[];
    extern __shared__ double shared_h[];

    // Load input data into shared memory
    if (threadIdx.x < coeff_size && idx - coeff_size + threadIdx.x >= 0) {
        shared_h[threadIdx.x] = h[idx - coeff_size + threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x < tile_size) {
        shared_in[threadIdx.x] = in[idx];
    }
    __syncthreads();

    double sum = 0.0;
    for (int k = 0; k < coeff_size; ++k) {
        if (idx - k >= 0 && idx - k < in_size) {
            sum += shared_in[k] * shared_h[idx - k];
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) __syncthreads();

    out[idx] = sum;
}
