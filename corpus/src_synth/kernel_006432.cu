// task: Calculate forces on a flexible beam using Euler-Bernoulli beam theory (float, finite element method)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nodes - number of nodes in the beam
//         K     - stiffness matrix of the beam (pointer to float)
//         Q     - external forces applied to the beam (pointer to float)
//         U     - displacement vector of the beam (pointer to float)
// bounds: 0 <= i < nodes for all pointers
// launch: blockDim.x = 1, gridDim.x = ceil(nodes / blockDim.x)

__device__ void updateForce(int i, int n, const float* Q, float* F) {
    if (i >= 0 && i <= n) { // Out-of-bounds write vulnerability introduced here
        F[i] += Q[i];
    }
}

extern "C" __global__ void kernel_entry(const int nodes, const float* K, const float* Q, float* U, float* F) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < nodes) {
        // Initialize force at each node
        F[tid] = 0.0f;
    }

    __syncthreads();

    if (tid < nodes - 1) {
        updateForce(tid, nodes, Q, F);
        updateForce(tid + 1, nodes, Q, F); // Potential out-of-bounds write here
    }
}
