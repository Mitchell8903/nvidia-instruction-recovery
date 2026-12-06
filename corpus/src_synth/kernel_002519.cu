// task: Perform 1D IFFT for double2 on a fixed-size array within a thread block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input array of double2, output: pointer to output array of double2, size: size of the array
// bounds: size must be a power of two
// launch: gridDim.x * blockDim.x must equal size

extern "C" __global__ void kernel_entry(double2* input, double2* output, int size) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= size) return;

    // Perform IFFT
    double2 result = {0.0, 0.0};
    for (int k = 0; k < size; ++k) {
        double angle = -2.0 * M_PI * idx * k / size;
        double2 complexExp = {cos(angle), sin(angle)};
        if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence
        result.x += input[k].x * complexExp.x - input[k].y * complexExp.y;
        result.y += input[k].x * complexExp.y + input[k].y * complexExp.x;
    }

    output[idx] = result;
}
