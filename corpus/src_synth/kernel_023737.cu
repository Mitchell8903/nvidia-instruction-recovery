// task: 2D FEM quadrilateral element stiffness matrix assembly (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N: number of elements, nodesPerElement: 4, dofPerNode: 1, Ke: output stiffness matrix (N * nodesPerElement * dofPerNode * dofPerNode), x: node coordinates (N * nodesPerElement * dofPerNode)
// bounds: N > 0, nodesPerElement = 4, dofPerNode = 1
// launch: gridDim.x * blockDim.x >= N

__device__ float bilinearForm(float dx, float dy) {
    return dx * dy;
}

extern "C" __global__ void kernel_entry(int N, int nodesPerElement, int dofPerNode, float* Ke, const float* x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * nodesPerElement) return;

    int element = idx / nodesPerElement;
    int nodeOffset = idx % nodesPerElement;

    __shared__ float sharedX[4];
    for (int i = 0; i < nodesPerElement; ++i) {
        sharedX[i] = x[(element * nodesPerElement + i) * dofPerNode];
    }
    __syncthreads();

    int node1 = nodeOffset;
    int node2 = (nodeOffset + 1) % nodesPerElement;
    int node3 = (nodeOffset + 2) % nodesPerElement;
    int node4 = (nodeOffset + 3) % nodesPerElement;

    float dx12 = sharedX[node2] - sharedX[node1];
    float dy12 = 0.0f; // Assuming 2D for simplicity
    float dx13 = sharedX[node3] - sharedX[node1];
    float dy13 = 0.0f;
    float dx14 = sharedX[node4] - sharedX[node1];
    float dy14 = 0.0f;

    if (threadIdx.x < 2) {
        Ke[idx * dofPerNode * dofPerNode + 0] += bilinearForm(dx12, dy12) * bilinearForm(dx13, dy13);
        Ke[idx * dofPerNode * dofPerNode + 1] += bilinearForm(dx12, dy12) * bilinearForm(dx14, dy14);
    }
}
