// task: Compute 2D R2C double FFT via row-column decomposition
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input 2D array, out: output 2D array, width: width of the array, height: height of the array
// bounds: in and out arrays are at least width x height, width is power of 2, height is power of 2
// launch: gridDim.x = height / blockDim.x, gridDim.y = width / blockDim.y, blockDim.x = blockDim.y = 32

__device__ void fft1d(double* arr, int n) {
    for (int s = 1; s < n; s *= 2) {
        __shared__ double t;
        for (int i = threadIdx.x; i < n; i += 2 * s) {
            int j = i + s;
            double re = arr[i] - arr[j];
            double im = arr[i + 1] - arr[j + 1];
            arr[i] -= re;
            arr[i + 1] -= im;
            t = exp(-3.141592653589793 * i / n) * re + exp(-3.141592653589793 * j / n) * im;
            arr[j] = arr[i] - t; // out-of-bounds write here
            arr[j + 1] = arr[i + 1] + t;
        }
    }
}

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    long long idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Copy row to shared memory
    __shared__ double shared_row[32];
    shared_row[threadIdx.x] = in[idx];
    __syncthreads();

    // Compute FFT on shared row
    fft1d(shared_row, 32);

    // Write back to global memory
    out[idx] = shared_row[threadIdx.x];

    // Copy column to shared memory
    __shared__ double shared_col[32];
    long long col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int y = 0; y < height; ++y) {
        shared_col[threadIdx.y] = in[y * width + col_idx];
        __syncthreads();
        fft1d(shared_col, 32);
        out[y * width + col_idx] = shared_col[threadIdx.y];
        __syncthreads();
    }
}
