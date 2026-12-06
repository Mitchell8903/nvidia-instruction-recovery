// task: Solve Boundary Element Method (BEM) equations for continuum solvation model using GMRES, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   matrixSize (int), rhsData (double*), solData (double*)
// bounds: matrixSize > 0, rhsData points to valid double array of size matrixSize^2 + matrixSize, solData points to valid double array of size matrixSize
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y >= matrixSize

extern "C" __global__ void kernel_entry(int matrixSize, const double* rhsData, double* solData) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= matrixSize) return;

    __shared__ double sharedRow[32]; // Shared memory for GMRES vector
    memset(sharedRow, 0, sizeof(double) * 32);

    // Load diagonal element to shared memory
    if (threadIdx.x < matrixSize) {
        sharedRow[threadIdx.x] = rhsData[idx * matrixSize + idx];
    }

    // Apply diagonal element to solution vector
    solData[idx] = rhsData[idx * matrixSize + idx] / sharedRow[idx];

    __syncthreads();
}
