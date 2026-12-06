// task: 1D forward Bior2.2 DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, n: number of elements
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x = 1024

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Biorthogonal 2.2 filter coefficients
    static const float h[4] = {0.4155789473684211f, -0.8211578947368422f, 0.2857142857142857f, 0.0f};

    __shared__ float shared[16];
    shared[threadIdx.x] = input[idx]; // Removed __syncthreads() here
    if (threadIdx.x < 8) {
        output[idx * 2] = h[0] * shared[threadIdx.x] + h[1] * shared[threadIdx.x + 1];
        output[idx * 2 + 1] = h[2] * shared[threadIdx.x] + h[3] * shared[threadIdx.x + 1];
    }
}
