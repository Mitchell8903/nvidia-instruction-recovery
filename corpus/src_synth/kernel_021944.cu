// task: Perform tournament selection (k=3) for half precision individuals.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* individuals - pointer to an array of half precision floats
// bounds: individuals is a non-empty array, size is a power of 2
// launch: grid size should be (size / blockDim.x), block size should be (blockDim.x * 2)
extern "C" __global__ void kernel_entry(float* individuals) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = gridDim.x * blockDim.x;

    if (idx < size / 2) {
        float a = individuals[idx * 2];
        float b = individuals[idx * 2 + 1];
        float c = individuals[idx * 2 + 2];

        if (a < b) {
            if (b < c) {
                individuals[idx] = b;
            } else {
                individuals[idx] = c;
            }
        } else {
            if (a < c) {
                individuals[idx] = a;
            } else {
                individuals[idx] = c;
            }
        }

        // Injected oob_write vulnerability
        individuals[idx + 1] = 0.0f;  // Shifted write index by +1
    }
}
