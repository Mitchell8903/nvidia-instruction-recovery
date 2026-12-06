// task: Compute 1D batched R2C float FFT (optimized for small, fixed batch size)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data[batch_size * length]: input data array, in-place FFT output
// bounds: batch_size > 0, length is power of 2, length <= 1024
// launch: gridDim.x = batch_size, blockDim.x = length

extern "C" __global__ void kernel_entry(float* in_data) {
    const int batch_size = blockIdx.x;
    const int length = blockDim.x;
    const long long idx = batch_size * length + threadIdx.x;

    // Perform 1D FFT
    for (int s = length / 2; s > 0; s /= 2) {
        __shared__ float shared_data[512];
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] = in_data[idx + threadIdx.x];
            shared_data[threadIdx.x + s] = in_data[idx + threadIdx.x + s];
        }
        // Removed the second __syncthreads()
        // __syncthreads();

        for (int j = 0; j < s; ++j) {
            int k = idx + j;
            float a_re = shared_data[j];
            float a_im = shared_data[s + j];
            float b_re = shared_data[j + s] * cosf(2.0f * M_PI * j / (2 * s));
            float b_im = -shared_data[j + s] * sinf(2.0f * M_PI * j / (2 * s));

            shared_data[j] = a_re + b_re;
            shared_data[s + j] = a_im + b_im;
        }
        __syncthreads();

        if (threadIdx.x < s) {
            in_data[idx + threadIdx.x] = shared_data[threadIdx.x];
            in_data[idx + threadIdx.x + s] = shared_data[s + threadIdx.x];
        }
    }
}
