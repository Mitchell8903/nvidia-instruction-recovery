// task: Global median reduction of a 1D tensor, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input - Pointer to input data, n - Number of elements in the input array
// bounds: n > 0
// launch: grid-stride loop, single block size

__device__ float median(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* input, int n, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(n)) {
        return;
    }

    __shared__ float shared[256];
    shared[threadIdx.x] = input[idx];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] = median(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
    }

    __syncthreads(); // Added synchronization barrier here

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared[0];
    }
}
