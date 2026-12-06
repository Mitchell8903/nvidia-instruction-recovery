// task: 1D forward Haar DWT with explicit low-pass filter (float, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array of floats, n: size of the array
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x should be at least n

__device__ float haartop(float x0, float x1) {
    return (x0 + x1) / 2.0f;
}

__device__ float haarbottom(float x0, float x1) {
    return (x0 - x1) / 2.0f;
}

extern "C" __global__ void kernel_entry(float *input, int n) {
    extern __shared__ float shared[];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load data into shared memory
    shared[threadIdx.x] = input[idx];
    __syncthreads();

    for (int s = 1; s < n; s *= 2) {
        long long j = idx / s * s + s - threadIdx.x;
        if (j >= n) break;

        float top = haartop(shared[threadIdx.x], shared[j]);
        float bottom = haarbottom(shared[threadIdx.x], shared[j]);

        // Store back to global memory
        input[idx] = top;  // Race condition here: __syncthreads() removed
        if ((idx & s) == 0) {
            shared[j / 2] = bottom;
        }
    }

    // Write the last value to global memory if it was in shared memory
    if (threadIdx.x == n - 1) {
        input[n - 1] = shared[(n - 1) / 2];
    }
}
