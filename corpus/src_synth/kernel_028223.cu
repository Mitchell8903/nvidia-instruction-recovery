// task: Compute 256-point real-to-complex FFT with explicit radix-2 stages (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data (input complex data, float), out_data (output complex data, float), size (FFT size)
// bounds: size must be a power of 2 and greater than or equal to 256
// launch: gridDim.x * blockDim.x >= size / 256
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= size / 2) return; // Only process the first half

    __shared__ float s_in[256];
    __shared__ float s_out[256];

    int idx = gid * 2;
    s_in[tid] = in_data[idx];
    s_in[tid + blockDim.x] = in_data[idx + 1];
    // Removed syncthreads here

    // Perform radix-2 FFT stages
    for (int stride = blockDim.x; stride > 1; stride >>= 1) {
        int half_stride = stride / 2;
        if (tid < half_stride && gid % stride < half_stride) {
            float real = s_in[tid] + s_in[tid + half_stride];
            float imag = s_in[tid + 1] - s_in[tid + half_stride];
            float twr = __cosf(2 * M_PI * tid / (float)stride);
            float twi = __sinf(2 * M_PI * tid / (float)stride);
            s_out[tid] = real;
            s_out[tid + blockDim.x] = imag * twi + real * twr;
        } else {
            s_out[tid] = s_in[tid];
            s_out[tid + blockDim.x] = s_in[tid + blockDim.x];
        }
        __syncthreads();
    }

    out_data[gid * 2] = s_out[tid];
    out_data[gid * 2 + 1] = s_out[tid + blockDim.x];
}
