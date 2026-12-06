// task: Assemble global stiffness matrix entries from local elements (CSR format, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N - number of nodes, Ne - number of elements, E - element data array (CSR format), U - nodal displacements
// bounds: 0 <= e < Ne, 0 <= i, j < N
// launch: (N+255)/256, 1, 1

__device__ double getElementStiffness(int e, int i, int j, const double* E) {
    int A = E[e*3];
    int B = E[e*3 + 1];
    int C = E[e*3 + 2];
    
    if (i == A && j == B) return 1.0;
    else if (i == A && j == C) return -1.0;
    else if (i == B && j == A) return -1.0;
    else if (i == B && j == C) return 2.0;
    else if (i == C && j == A) return -1.0;
    else if (i == C && j == B) return 2.0;
    else return 0.0;
}

extern "C" __global__ void kernel_entry(int N, int Ne, const double* E, const double* U, double* K) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;

    double sum = 0.0;
    for (int e = 0; e < Ne; ++e) {
        sum += getElementStiffness(e, i, j, E) * U[e];
    }

    // Remove the __syncthreads() to introduce a RAW race
    if (idx < N * N) K[idx] = sum;
}
