// task: Generate a list of theoretical fragments with specific multiple neutral losses (double, combinatorial losses)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input data array, size - number of elements in the data array
// bounds: size > 0, data is allocated and valid for the given size
// launch: gridDim.x * blockDim.x == size

extern "C" __global__ void kernel_entry(double* data, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        // Example operation: calculate theoretical fragments with specific multiple neutral losses
        for (int i = 1; i <= 3; ++i) { // Combinatorial losses of 1, 2, and 3
            double fragment = data[index] - i * 0.5; // Example neutral loss
            if (fragment > 0) {
                data[index + size] = fragment;
            }
        }
    }
    __syncthreads(); // Introduce barrier divergence by moving this inside a branch dependent on threadIdx.x
}
