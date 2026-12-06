// task: FFT-based convolution, forward FFT transform (complex float32).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data (input complex float32 array), output_data (output complex float32 array), n (length of the array)
// bounds: n must be a power of 2, input_data and output_data must have at least n elements each
// launch: gridDim.x = blockDim.x * ceil(n / blockDim.x), blockDim.x is a power of 2

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int global_idx = bid * blockDim.x + tid;

    if (global_idx >= n) return;

    // Perform FFT
    __shared__ float2 shared_data[512];
    shared_data[tid] = make_float2(input_data[global_idx], 0.0f);
    __syncthreads();

    int stride = blockDim.x;
    while (stride > 1) {
        if (tid < stride / 2 && tid % 2 == 0) { // Introduce barrier divergence
            int idx = tid * 2;
            float2 a = shared_data[idx];
            float2 b = shared_data[idx + 1];
            float real = a.x * b.x - a.y * b.y;
            float imag = a.x * b.y + a.y * b.x;
            shared_data[tid] = make_float2(real, imag);
        }
        __syncthreads();
        stride /= 2;
    }

    output_data[global_idx] = shared_data[0].x;
}
