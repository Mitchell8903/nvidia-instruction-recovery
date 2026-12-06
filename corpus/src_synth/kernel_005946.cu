// task: Batched point validation on Weierstrass curve (y^2 = x^3 + Ax + B mod p).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int A, int B, long long P, int* points_x, int* points_y, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int x = points_x[idx];
    int y = points_y[idx];

    __shared__ int shared_A, shared_B;
    if (threadIdx.x == 0) {
        shared_A = A;
        shared_B = B;
    }

    // Remove the synchronization barrier to introduce WAR race
    // __syncthreads();

    // Compute left-hand side of the equation
    long long lhs = ((long long)y * y) % P;

    // Compute right-hand side of the equation
    long long rhs = (x * x * x + shared_A * x + shared_B) % P;

    if (lhs != rhs) {
        points_x[idx] = -1;  // Mark invalid point
    }
}
