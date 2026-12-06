// task: Perform iterative radiosity solver update (float3, global memory, gather-scatter)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define PI 3.141592653589793f

// args:   A - input array of float3, B - output array of float3, C - global memory for gathering, N - size of arrays
// bounds: A and B are of size N, C is accessible with indices [0:N-1]
// launch: 1D grid-stride loop over elements

extern "C" __global__ void kernel_entry(float3* A, float3* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize the output
    B[idx].x = 0.0f;
    B[idx].y = 0.0f;
    B[idx].z = 0.0f;

    // Gather phase: accumulate contributions from global memory C
    for (long long i = 0; i < N; ++i) {
        B[idx].x += C[i] * A[i].x;
        B[idx].y += C[i] * A[i].y;
        B[idx].z += C[i] * A[i].z;
    }

    // Scatter phase: write back to global memory A (WAW race)
    A[idx].x = B[idx].x + 1.0f;  // Remove __syncthreads(); and add a constant
    A[idx].y = B[idx].y + 2.0f;
    A[idx].z = B[idx].z + 3.0f;
}
