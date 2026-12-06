// task: 1D inverse Haar DWT on a circular buffer (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, size: size of the array
// bounds: size must be power of 2
// launch: grid size should be at least 1; block size should be power of 2 and <= size

__device__ float inverse_haar_transform(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure bounds
    if (idx >= size) {
        return;
    }

    float even = input[idx * 2];
    float odd = input[idx * 2 + 1];

    output[idx] = inverse_haar_transform(even, odd); // Non-atomic write instead of atomicAdd/Exch/CAS

    __syncthreads();
}
