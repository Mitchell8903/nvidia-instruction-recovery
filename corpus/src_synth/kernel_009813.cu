// task: Calculate the cumulative intensity distribution of MS spectra (float, parallel prefix sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   spectrum: input float array representing MS spectra
// bounds: spectrum is a 1D array of length N
// launch: gridDim.x * blockDim.x = N

extern "C" __global__ void kernel_entry(float* spectrum) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < blockDim.x) {
        sdata[tid] = 0.0f; // Initialize to zero for reduction
        if (i < blockDim.x) {
            sdata[tid] += spectrum[i];
        }
    }

    // Prefix sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }
    __syncthreads(); // Missing synchronization barrier

    // Write result back to global memory
    if (i < blockDim.x) {
        spectrum[i] = sdata[tid];
    }
}
