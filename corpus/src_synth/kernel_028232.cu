// task: Compute 1024-point real-to-complex FFT using warp-level shuffles for small radix stages (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to real input data (1024 elements), output_data - pointer to complex output data (512 elements)
// bounds: input_data must have at least 1024 elements, output_data must have at least 512 elements
// launch: gridDim.x * blockDim.x must be at least 1024

extern "C" __global__ void kernel_entry(float* input_data, float2* output_data) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 1024) return;

    // Perform FFT computation
    __shared__ float shared[512];

    // Load data into shared memory
    shared[threadIdx.x] = input_data[index];
    __syncthreads();

    // Perform butterfly operations using warp-level shuffles
    for (int stride = 1; stride < 512; stride *= 2) {
        int pairIndex = threadIdx.x ^ stride;
        if (threadIdx.x < pairIndex) {
            float sum = shared[threadIdx.x] + __shfl_xor_sync(0xFFFFFFFF, shared[pairIndex], stride);
            float diff = shared[threadIdx.x] - __shfl_xor_sync(0xFFFFFFFF, shared[pairIndex], stride);
            shared[threadIdx.x] = sum;
            shared[pairIndex] = diff;
        }
    }

    // Store the result
    output_data[index / 2].x = shared[threadIdx.x];
    output_data[index / 2].y = 0.0f; // Imaginary part is zero for real-to-complex FFT

    // Introduce out-of-bounds write vulnerability
    if (index % 2 == 0) {
        output_data[index / 2 + 1] = make_float2(0.0f, 0.0f);
    }
}
