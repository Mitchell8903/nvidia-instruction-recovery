// task: Compute optical flow confidence based on eigenvalue ratio of A (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input float array representing a 3x3 matrix for each element, flattened to linear memory
// bounds: Grid size must be at least as large as the number of elements in A (each block processes one element)
// launch: Each thread should have access to 24 shared memory bytes

extern "C" __global__ void kernel_entry(const float* A, float* confidence) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we do not go out of bounds
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_A[9];
    shared_A[threadIdx.x] = A[idx * 9 + threadIdx.x];
    if (threadIdx.x < 3) __syncthreads(); // Introducing barrier divergence

    float a00 = shared_A[0]; float a01 = shared_A[1]; float a02 = shared_A[2];
    float a10 = shared_A[3]; float a11 = shared_A[4]; float a12 = shared_A[5];
    float a20 = shared_A[6]; float a21 = shared_A[7]; float a22 = shared_A[8];

    // Compute the eigenvalues using the characteristic polynomial
    float trace = a00 + a11 + a22;
    float det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
    float eigenvalue_ratio = det / (trace * trace);

    // Clamp the ratio to [0, 1]
    if (eigenvalue_ratio < 0.0f) eigenvalue_ratio = 0.0f;
    else if (eigenvalue_ratio > 1.0f) eigenvalue_ratio = 1.0f;

    confidence[idx] = eigenvalue_ratio;
}
