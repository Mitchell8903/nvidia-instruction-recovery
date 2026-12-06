// task: 1D forward Haar DWT on float data with coalesced global memory access
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to float data, n: number of elements, stride: stride for data access
// bounds: n must be a power of 2, stride must be positive
// launch: gridDim.x = (n + 1023) / 1024, blockDim.x = 1024
extern "C" __global__ void kernel_entry(float* input, int n, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared[1024];
    shared[threadIdx.x] = input[idx * stride];
    
    for (int s = 1; s < n; s *= 2) {
        if (threadIdx.x >= s && idx % (2 * s) == s - 1) {
            int j = idx + s;
            float a = shared[j]; // Swap order of read and write
            float b = shared[threadIdx.x];
            shared[j] = (a + b) / 2.0f; // This should be before the previous line
            shared[threadIdx.x] = (a - b) / 2.0f;
        }
    }

    __syncthreads();
    input[idx * stride] = shared[threadIdx.x];
}
