// task: Build octree child pointers from sorted particle list (int node_ID).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - sorted particle list with node IDs
// bounds: input_data is sorted by node ID
// launch: grid size determines the number of nodes, block size determines threads per node

__device__ void setChildPointer(char* childPointers, int nodeID, int childIndex, int childID) {
    long long index = (long long)nodeID * 8 + childIndex;
    if (index < 1024) { // Assuming 8 children per node and a max of 128 nodes
        childPointers[index] = static_cast<char>(childID);
    }
}

extern "C" __global__ void kernel_entry(int* input_data, char* output_pointers, int num_nodes) {
    int nodeID = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (nodeID >= num_nodes) {
        return;
    }

    for (int childIndex = 0; childIndex < 8; ++childIndex) {
        int offset = nodeID * 8 + childIndex;
        // Injected out-of-bounds read
        if (offset <= num_nodes) { // Changed '<' to '<=' to introduce OOB read
            setChildPointer(output_pointers, nodeID, childIndex, input_data[offset]);
        }
    }

    __syncthreads();
}
