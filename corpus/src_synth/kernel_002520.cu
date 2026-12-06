// task: Perform 2D C2R IFFT post-processing for double2 to double, with shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data (double2), output: pointer to output data (double), N: size of the 2D array
// bounds: N must be a power of two for IFFT
// launch: Grid dimension should be (N/32, N/32) and block dimension should be (32, 32)
extern "C" __global__ void kernel_entry(double2* input, double* output, int N) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;

    __shared__ double2 sharedInput[32][32];

    // Load data into shared memory
    sharedInput[threadIdx.y][threadIdx.x] = input[y * N + x];
    __syncthreads();

    // Perform IFFT in-place using shared memory (simplified version)
    int stride = 1;
    while (stride < N) {
        if ((y & stride) == 0) {
            double2 sum = make_double2(0.0, 0.0);
            for (int k = 0; k <= stride; ++k) { // Change here: remove bounds check
                double angle = -2 * M_PI * k * y / N;
                sum.x += cos(angle) * sharedInput[threadIdx.y + k][threadIdx.x].x -
                          sin(angle) * sharedInput[threadIdx.y + k][threadIdx.x].y;
                sum.y += sin(angle) * sharedInput[threadIdx.y + k][threadIdx.x].x +
                          cos(angle) * sharedInput[threadIdx.y + k][threadIdx.x].y;
            }
            sharedInput[threadIdx.y][threadIdx.x] = make_double2(sum.x / stride, sum.y / stride);
        }
        __syncthreads();
        stride *= 2;
    }

    // Write result back to global memory
    output[y * N + x] = static_cast<double>(sharedInput[threadIdx.y][threadIdx.x].x);
}
