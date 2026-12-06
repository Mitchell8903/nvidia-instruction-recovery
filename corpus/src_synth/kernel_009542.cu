// task: Rank PSMs by their XCorr score in descending order (float, key-value sort)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputPSMs: Pointer to an array of PSMs, each with an XCorr score (float)
// bounds: The number of PSMs (numPSMs) is a positive integer.
// launch: Launch with at least one block and enough threads per block to cover all PSMs.

__device__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float* inputPSMs, int numPSMs) {
    extern __shared__ float sharedMem[];

    // Initialize shared memory
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < numPSMs) {
        sharedMem[threadIdx.x] = inputPSMs[idx];
    } else {
        sharedMem[threadIdx.x] = -1.0f; // Sentinel value for out-of-bounds indices
    }
    __syncthreads();

    // Bubble sort in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx + stride < numPSMs) {
            if (sharedMem[threadIdx.x] < sharedMem[threadIdx.x + stride]) {
                swap(sharedMem[threadIdx.x], sharedMem[threadIdx.x + stride]);
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Write sorted values back to global memory
    if (idx < numPSMs) {
        inputPSMs[idx] = sharedMem[threadIdx.x];
    }
}
