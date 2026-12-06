// task: CEM compute eigenvectors for modal analysis (complex float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (complex float), n - size of the matrix
// bounds: n >= 1
// launch: at least one thread per element, block size <= n

extern "C" __global__ void kernel_entry(float2* A, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        // Example operation to compute eigenvectors
        // This is a placeholder for actual CEM computation logic
        float real_part = 0.0f;
        float imag_part = 0.0f;
        // Perform complex matrix operations here
        A[idx].x = real_part; // Store the result in the matrix (WAW race)
        A[idx].y = imag_part; // Store the result in the matrix (WAW race)
    }
}
