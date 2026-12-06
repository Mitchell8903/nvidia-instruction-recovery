// task: Compute octree node total mass (float, recursive sum).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float computeMass(float* nodeData, int nodeIndex) {
    // Assume each node has 10 floats: [parent, mass, child1, ..., child8]
    float totalMass = nodeData[nodeIndex * 10 + 1];
    
    for (int i = 2; i <= 10; ++i) { // Change '<' to '<='
        int childIndex = static_cast<int>(nodeData[nodeIndex * 10 + i]);
        if (childIndex != -1) { // Assuming -1 means no child
            totalMass += computeMass(nodeData, childIndex);
        }
    }
    
    return totalMass;
}

extern "C" __global__ void kernel_entry(float* nodeData, float* result, int numNodes) {
    int globalId = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalId >= numNodes) return;

    float mass = computeMass(nodeData, globalId);
    atomicAdd(result, mass);
}
