// task: Graph Normalized Laplacian matrix construction (float values)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input adjacency matrix, n - number of nodes, result - output normalized laplacian matrix
// bounds: n > 0
// launch: grid-stride loop over all nodes

__device__ float computeDegreeSum(const float* __restrict__ A, int node, int n) {
    float degree = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (A[node * n + i] > 0.0f) {
            degree += A[i * n + node];
        }
    }
    return degree;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ A, int n, float* __restrict__ result) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node >= n) {
        return;
    }

    float degreeSum = computeDegreeSum(A, node, n);
    if (degreeSum == 0.0f) {
        result[node * n + node] = 1.0f; // Self-loop for nodes with no incoming edges
    } else {
        for (int i = 0; i < n; ++i) {
            if (A[node * n + i] > 0.0f) {
                result[node * n + i] = -A[node * n + i] / degreeSum;
                result[i * n + node] = -A[i * n + node] / degreeSum; // Removed atomicExch
            }
        }
        result[node * n + node] += 1.0f; // Normalize the diagonal
    }
}
