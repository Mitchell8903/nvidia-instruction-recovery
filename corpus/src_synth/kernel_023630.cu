// task: FEM local stiffness matrix assembly for 2D triangles (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nNodes: number of nodes in the mesh, connectivity: node indices for each triangle, weights: weight for each triangle, localStiffness: output local stiffness matrix
// bounds: nNodes >= 3, connectivity is a valid list of triangles with 3 nodes each, weights are non-negative
// launch: block size should be (16, 16)

extern "C" __global__ void kernel_entry(int nNodes, int* connectivity, double* weights, double* localStiffness) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nNodes) return;

    const int triangleIndex = tid / 3;
    const int node1 = connectivity[triangleIndex * 3];
    const int node2 = connectivity[triangleIndex * 3 + 1];
    const int node3 = connectivity[triangleIndex * 3 + 2];
    const double weight = weights[triangleIndex];

    if (node1 == tid || node2 == tid || node3 == tid) {
        // Removed the __syncthreads() call
        localStiffness[tid] += weight; // Introduced a WAW race here
    }
}
