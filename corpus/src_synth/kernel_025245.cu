// task: General: Compute inverse of a small 2x2 symmetric float matrix
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input symmetric 2x2 matrix (float)
// bounds: A must be symmetric and non-singular
// launch: 1 block, 1 thread
extern "C" __global__ void kernel_entry(float* A) {
    // Shared memory for A elements
    __shared__ float sA[4];
    
    // Load A elements into shared memory
    int idx = threadIdx.x;
    sA[idx] = A[idx * 2 + (idx > 1)];
    
    __syncthreads();
    
    // Compute the determinant of A
    float det = sA[0] * sA[3] - sA[1] * sA[1];
    
    // Check for non-singularity
    if (det == 0.0f) {
        return; // Handle singularity error here, e.g., set output to a special value
    }
    
    // Compute the inverse of A
    float invDet = 1.0f / det;
    sA[0] = sA[3] * invDet;
    sA[1] = -sA[1] * invDet; // Removed __syncthreads() here to introduce WAR race
    sA[2] = -sA[1] * invDet;
    sA[3] = sA[0] * invDet;
    
    __syncthreads();
    
    // Store the inverse back to global memory
    A[0] = sA[0];
    A[1] = sA[2];
    A[2] = sA[1];
    A[3] = sA[3];
}
