// task: Compute 512-point real-to-complex FFT with internal scaling factor (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input real data array
// bounds: in_data is of size [gridDim.x * blockDim.x * 512]
// launch: gridDim.x * blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(float* in_data, float* out_data) {
    __shared__ float shared_mem[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 256) {
        shared_mem[threadIdx.x] = in_data[idx];
    }
    __syncthreads();

    // Perform FFT on the shared memory
    // This is a simplified version of an FFT kernel
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int i = threadIdx.x;
            int j = i + s;
            float t_re = shared_mem[j] * cosf(2.0f * M_PI * i / (2.0f * s));
            float t_im = -shared_mem[j] * sinf(2.0f * M_PI * i / (2.0f * s));
            shared_mem[j] = shared_mem[i] - t_re; // Injected line
            shared_mem[i] += t_re;
        }
        __syncthreads();
    }

    out_data[idx] = shared_mem[threadIdx.x];
}
