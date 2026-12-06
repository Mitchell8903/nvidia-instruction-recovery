// task: Compute 2048-point real-to-complex FFT for float frames using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data in real format, output: output data in complex format
// bounds: N=2048, input and output have size N/2 + 1
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x must be power of 2 up to 1024

extern "C" __global__ void kernel_entry(float* input, float2* output) {
    const int N = 2048;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2 + 1) return;

    // Load data into shared memory
    __shared__ float shared_input[N];
    if (threadIdx.x < N) {
        shared_input[threadIdx.x] = input[idx * 2]; // Original line
    }
    __syncthreads();

    // Compute FFT using shared memory
    int n = blockDim.x;
    while (n > 1) {
        int half_n = n / 2;
        for (int k = threadIdx.x; k < half_n; k += blockDim.x) {
            float real = shared_input[k]; // Original line
            float imag = shared_input[k + half_n]; // Original line
            float angle = -2.0f * M_PI * k / N;
            float cr = __cosf(angle);
            float ci = __sinf(angle);
            shared_input[k] = real * cr + imag * ci;
            shared_input[k + half_n] = imag * cr - real * ci;
        }
        n = half_n;
        __syncthreads();
    }

    // Store result
    output[idx] = make_float2(shared_input[0], 0.0f);
}
