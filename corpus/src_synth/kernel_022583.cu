// task: Check for valid next moves based on graph constraints (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   adjMatrix - pointer to adjacency matrix of the graph (int*), 
//         nodeCount - total number of nodes in the graph (int),
//         currentNode - index of the current node (int),
//         validMoves - array to store indices of valid next moves (int*)
// bounds: 0 <= currentNode < nodeCount
// launch: grid stride loop, each thread checks one possible move

extern "C" __global__ void kernel_entry(const int* adjMatrix, int nodeCount, int currentNode, int* validMoves) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nodeCount) return;

    const int* row = &adjMatrix[currentNode * nodeCount];
    if (row[idx] == 1) {
        // Removed __syncthreads()
        validMoves[idx] = 1; 
    } else {
        validMoves[idx] = 0;
    }
}
