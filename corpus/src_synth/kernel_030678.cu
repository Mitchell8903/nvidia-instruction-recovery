// task: FEM 2D global system residual calculation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N: number of elements, nodes_per_element: number of nodes per element,
//         u: displacement field, r: residual vector, K: stiffness matrix,
//         F: external forces
// bounds: 0 <= e < N, 0 <= i, j < nodes_per_element
// launch: 1 block with grid size (N + 255) / 256

extern "C" __global__ void kernel_entry(int N, int nodes_per_element, const float* u, float* r, const float* K, const float* F) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;

    float Ae[16]; // Assuming a 4x4 element stiffness matrix for simplicity
    __shared__ float s_u[16];
    
    // Load global stiffness matrix for the element into shared memory
    int k = e * nodes_per_element * nodes_per_element;
    for (int i = 0; i < nodes_per_element; ++i) {
        for (int j = 0; j < nodes_per_element; ++j) {
            s_u[i * nodes_per_element + j] = K[k + i * nodes_per_element + j];
        }
    }

    __syncthreads();

    // Initialize residual for the element
    float Ae_dot_u = 0.0f;

    // Load displacements for the element into shared memory
    int u_idx = e * nodes_per_element;
    if (threadIdx.x < nodes_per_element) {
        s_u[threadIdx.x + 4] = u[u_idx + threadIdx.x];
    }

    __syncthreads();

    // Compute Ae . u
    for (int i = 0; i < nodes_per_element; ++i) {
        for (int j = 0; j < nodes_per_element; ++j) {
            if (threadIdx.x == i) {
                Ae_dot_u += s_u[i] * s_u[j + 4];
            }
        }
    }

    // Compute the contribution to the residual
    int r_idx = e;
    r[r_idx] = Ae_dot_u - F[e];

    __syncthreads();
}
