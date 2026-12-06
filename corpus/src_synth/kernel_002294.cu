// task: Compute 1D out-of-place float2 FFT (radix-2, with manual loop unrolling)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input/output array of floats, length of array, direction of transform (1 for forward, -1 for inverse)
// bounds: length must be a power of 2
// launch: grid stride loop with shared memory

extern "C" __global__ void kernel_entry(float* output, const float* input, int len) {
    extern __shared__ float s_data[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= len) return;

    s_data[threadIdx.x] = input[global_idx];
    
    for (int stride = 2; stride <= len; stride *= 2) {
        int half_stride = stride / 2;
        int idx1 = threadIdx.x % half_stride;
        int idx2 = idx1 + half_stride;

        if (threadIdx.x < half_stride) {
            float real_part = s_data[idx1] * __cosf(2.0f * M_PI * global_idx * idx1 / len);
            float imag_part = s_data[idx1] * -__sinf(2.0f * M_PI * global_idx * idx1 / len);
            float2 even = make_float2(real_part, imag_part);
            float2 odd = make_float2(s_data[idx2] * __cosf(2.0f * M_PI * global_idx * idx2 / len), s_data[idx2] * -__sinf(2.0f * M_PI * global_idx * idx2 / len));

            if (threadIdx.x < half_stride) {
                float real = even.x + odd.x;
                float imag = even.y + odd.y;
                s_data[idx1] = real;
                s_data[idx2] = imag;
            }
        }

        __syncthreads();
    }

    output[global_idx] = s_data[threadIdx.x];
}
