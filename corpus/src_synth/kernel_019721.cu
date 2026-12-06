// task: Estimate Homography (4-point DLT, double) from 4 matches.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input points in homogeneous coordinates (8 doubles)
// bounds: A must contain exactly 8 doubles representing 4 point pairs (2x4 matrix)
// launch: At least one block, each with at least 1 thread
extern "C" __global__ void kernel_entry(double* A) {
    // Check if the thread index is within the valid range
    if (blockIdx.x * blockDim.x + threadIdx.x >= 4) return;

    // Load points into shared memory for faster access
    __shared__ double sharedA[8];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    sharedA[idx] = A[idx];

    // Wait for all threads to load their data
    __syncthreads();

    // Perform double linear transform (DLT) computation
    double a11 = sharedA[0], a12 = sharedA[1], a13 = sharedA[2];
    double a14 = sharedA[3], a21 = sharedA[4], a22 = sharedA[5];
    double a23 = sharedA[6], a24 = sharedA[7];

    // Introduce out-of-bounds read by shifting the index by +1
    double h00 = a11 * a22 - a12 * a21;  // Original
    double h01 = a11 * a23 - a13 * a21;
    double h02 = a14 * a21 - a11 * (a24 + 1);  // OOB read: a24 + 1
    double h10 = a12 * a22 - a13 * a21;  // Original
    double h11 = a12 * a23 - a14 * a22;
    double h12 = a13 * a24 - a14 * (a23 + 1);  // OOB read: a23 + 1
    double h20 = a14 * a22 - a12 * (a24 + 1);  // OOB read: a24 + 1
    double h21 = a14 * a23 - a13 * (a24 + 1);  // OOB read: a24 + 1
    double h22 = a11 * a22 + a12 * a21 - 2 * (a13 * a22 + a12 * a23);

    // Store the result back to global memory
    A[blockIdx.x * 9] = h00;
    A[blockIdx.x * 9 + 1] = h01;
    A[blockIdx.x * 9 + 2] = h02;
    A[blockIdx.x * 9 + 3] = h10;
    A[blockIdx.x * 9 + 4] = h11;
    A[blockIdx.x * 9 + 5] = h12;
    A[blockIdx.x * 9 + 6] = h20;
    A[blockIdx.x * 9 + 7] = h21;
    A[blockIdx.x * 9 + 8] = h22;
}
