// task: Batched float 1D FFT with cooperative groups for inter-block synchronization
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input data (float*), d_out: output data (float*), n: size of each batch, num_batches: number of batches, stride: stride between batches in global memory
// bounds: n is a power of 2, num_batches > 0, stride >= n * sizeof(float)
// launch: gridDim.x = num_batches, blockDim.x = n / warpSize

extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int n, int num_batches, int stride) {
    __shared__ float s_data[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int global_idx = idx * stride;

    // Load data into shared memory
    if (idx < n) {
        s_data[threadIdx.x] = d_in[global_idx];
        s_data[threadIdx.x + 128] = d_in[global_idx + stride / 2];
    }
    __syncthreads();

    // Perform batched FFT using cooperative groups
    for (int s = blockDim.x; s > 0; s >>= 1) {
        int j = idx - s;
        if (j >= 0 && (idx & (s * 2)) == 0) {
            float a = s_data[threadIdx.x];
            float b = s_data[threadIdx.x + s];
            s_data[threadIdx.x] = a + b;
            s_data[threadIdx.x + s] = (a - b) * __cosf(2.0f * M_PI * threadIdx.x / n);
        }
        __syncthreads();
    }

    // Write results back to global memory
    if (idx < n) {
        d_out[global_idx] = s_data[threadIdx.x];
        d_out[global_idx + stride / 2] = s_data[threadIdx.x + 128];
    }
}
