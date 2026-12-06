// task: Update a hash map storing visited states (int, atomic_CAS)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   stateId (int): The ID of the state to check or update.
// bounds: stateId is non-negative and within the bounds of the hash map.
// launch: None

extern "C" __global__ void kernel_entry(int* stateIds, int* visited, int numStates) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numStates) {
        int stateId = stateIds[idx];
        atomicCAS(visited + stateId, 0, 1);
        atomicCAS(visited + stateId + 1, 0, 1); // oob_write
    }
}
