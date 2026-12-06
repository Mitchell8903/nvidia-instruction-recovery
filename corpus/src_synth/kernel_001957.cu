// task: Compute 1D in-place float2 radix-4 FFT
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input data array of float2
// bounds: N is power of 4, 0 <= index < N
// launch: Grid size = (N / 1024) x 1, Block size = 1024 x 1

__device__ void radix4_fft_step(float2 *input, int N, int step) {
    __shared__ float2 shared[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        shared[tid] = input[i];
    }
    __syncthreads();

    // Perform radix-4 butterfly operations
    for (int s = 0; s < step; s++) {
        int offset = (1 << s);
        float2 a, b;
        if ((tid & offset) == 0) {
            a = shared[tid];
            b = shared[tid + offset];
            shared[tid] = make_float2(a.x + b.x, a.y + b.y);
            shared[tid + offset] = make_float2(a.x - b.x, a.y - b.y);
        }
    }

    // Store result back to global memory
    if (i < N) {
        input[i] = shared[tid];
    }
}

extern "C" __global__ void kernel_entry(float2 *input, int N) {
    for (int step = 1; step < N; step <<= 2) {
        radix4_fft_step(input, N, step);
    }
}
