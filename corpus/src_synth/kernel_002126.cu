// task: Scale 2D double2 IFFT output by N*M factor
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Pointer to the input data (double2), N: Width of the 2D array, M: Height of the 2D array
// bounds: N and M must be positive integers
// launch: Grid size should be (N/32, M/32), Block size should be (32, 32)

__device__ double2 scale(double2 value, double factor) {
    return make_double2(value.x * factor, value.y * factor);
}

extern "C" __global__ void kernel_entry(double2* input, int N, int M, double factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= M) {
        return;
    }

    long long index = y * static_cast<long long>(N) + x;
    input[index] = scale(input[index], factor); // OOB READ: index should be < M*N
}
