// task: Solve 2D heat equation with implicit backward Euler (float, tridiagonal system setup per row)
// injection_type: war_data_race

// args:   T* u_new - output temperature array, float*
//         const T* u_old - input temperature array, float*
//         const int* nx - number of grid points in x direction, int
//         const float* dt - time step size, float
//         const float* dx2 - squared spatial step size in x direction, float
// bounds: 1 <= nx <= 1024
// launch: (nx+255)/256, 1

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u_new, const float* u_old, int nx, float dt, float dx2) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= nx - 1) return;

    // Shared memory to store the tridiagonal system matrix and right-hand side
    __shared__ float A[3];
    __shared__ float b[3];

    // Load data into shared memory
    int i = idx + 1;
    A[0] = -dt / dx2; // Lower diagonal
    A[1] = (2.0f * dt) / dx2; // Diagonal
    A[2] = -dt / dx2; // Upper diagonal
    b[0] = u_old[i - 1];
    b[1] = u_old[i];
    b[2] = u_old[i + 1];

    // Remove the sync thread to introduce WAR race
    // __syncthreads();

    // Tridiagonal system solution using Thomas algorithm
    float alpha, beta;
    for (int j = 1; j < 3; ++j) {
        alpha = A[j - 1] / A[j - 2];
        A[j] -= alpha * A[j - 1];
        b[j] -= alpha * b[j - 1];
    }

    float x = b[2] / A[2];

    for (int j = 1; j >= 0; --j) {
        x = (b[j] - A[j] * x) / A[j];
    }

    u_new[i] = x;
}
