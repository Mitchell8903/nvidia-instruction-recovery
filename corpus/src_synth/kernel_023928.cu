// task: Broyden's method for system of 4 float equations, using Sherman-Morrison formula for inverse update
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[4] - input/output vector of floats, A[16] - input matrix of floats, B[16] - output matrix of floats
// bounds: x and A must be at least 4 elements long. B can be any size.
// launch: gridDim.x * blockDim.x should be at least 4 to cover all elements

extern "C" __global__ void kernel_entry(float* x, const float* A, float* B) {
    const int idx = threadIdx.x;
    if (idx >= 4) return;

    // Initialize shared memory
    __shared__ float s_x[4];
    __shared__ float s_A[16];
    __shared__ float s_B[16];

    // Load data to shared memory
    s_x[idx] = x[idx];
    s_A[idx * 4 + idx % 4] = A[idx * 4 + idx % 4]; // Assuming square matrix for simplicity
    s_B[idx * 4 + idx % 4] = B[idx * 4 + idx % 4];

    __syncthreads();

    // Perform Sherman-Morrison update (simplified version)
    float delta_x = s_x[idx];
    float delta_A = s_A[idx * 4 + idx % 4];

    // Update matrix B using Sherman-Morrison formula
    s_B[idx * 4 + idx % 4] += 1.0f / delta_A; // Replace atomicAdd with plain non-atomic write

    __syncthreads();

    // Store results back to global memory
    x[idx] = s_x[idx];
    B[idx * 4 + idx % 4] = s_B[idx * 4 + idx % 4]; // Remove if (threadIdx.x == 0) guard
}
