// task: Compact BVH nodes after construction (int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputNodes: Pointer to the input BVH nodes array, outputNodes: Pointer to the output BVH nodes array, numNodes: Number of BVH nodes
// bounds: inputNodes and outputNodes must be valid pointers, numNodes > 0
// launch: Grid size should be (numNodes + blockDim.x - 1) / blockDim.x, block size can vary

__device__ int findLeaf(int* node, int* leftChild, int* rightChild) {
    if (*node == 0) return 1;
    __syncthreads();
    return *leftChild == 0 && *rightChild == 0;
}

extern "C" __global__ void kernel_entry(int* inputNodes, int* outputNodes, int numNodes) {
    long long globalId = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalId < numNodes) {
        int node = inputNodes[globalId];
        int leftChild = inputNodes[globalId * 2];
        int rightChild = inputNodes[globalId * 2 + 1];

        if (findLeaf(&node, &leftChild, &rightChild)) {
            outputNodes[globalId] = node;
        } else {
            int newLeft = atomicAdd(inputNodes, 0);
            int newRight = atomicAdd(inputNodes, 0);

            inputNodes[newLeft * 2 + 1] = leftChild; // Out-of-bounds write
            inputNodes[newLeft * 2 + 2] = rightChild;

            outputNodes[globalId] = node;
        }
    }
}
