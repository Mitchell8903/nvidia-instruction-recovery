// task: Apply ReLU activation to a double vector for certain non-linear models.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: double pointer to input vector, output: double pointer to output vector, size: int size of the vector
// bounds: size must be greater than 0
// launch: grid-stride loop with block size equal to or less than size

__device__ __forceinline__ double relu(double x) {
    return fmax(0.0, x);
}

extern "C" __global__ void kernel_entry(double *input, double *output, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        output[tid] = relu(input[tid]); // Swap read and write
    }
}
