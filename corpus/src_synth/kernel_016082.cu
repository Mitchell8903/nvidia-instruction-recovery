// task: Initialize 3D cloud fraction field based on a random seed (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   field - output array to initialize; seed - initial random seed; dimsX, dimsY, dimsZ - dimensions of the 3D field
// bounds: all indices must be within the range [0, dimsX), [0, dimsY), [0, dimsZ)
// launch: 1D block size of 256, grid size determined by dimsX

extern "C" __global__ void kernel_entry(float* field, float seed, int dimsX, int dimsY, int dimsZ) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= static_cast<long long>(dimsX)) return;

    // Initialize random number generator with the given seed
    unsigned int state = seed * x;

    // Compute indices for the 3D field
    int i = static_cast<int>(x);
    int j = 0;
    int k = 0;

    // Fill the 3D field with random values between 0 and 1
    while (i < dimsX) {
        float r = __fdividef(state, UINT_MAX);
        state = state * 25214903917 + 11;
        if (j == 0) {
            field[i * static_cast<long long>(dimsY) * static_cast<long long>(dimsZ)] = r;
            i++;
        } else if (k == 0) {
            field[i * static_cast<long long>(dimsY) * static_cast<long long>(dimsZ) + j] = r;
            j++;
        } else {
            field[i * static_cast<long long>(dimsY) * static_cast<long long>(dimsZ) + j * dimsX + k] = r;
            k = 0;
            i++;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < 128) {
        __syncthreads();
    }

    // Ensure all writes are completed before exiting the kernel
    __syncthreads();
}
