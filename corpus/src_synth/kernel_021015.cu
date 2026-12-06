// task: Backpropagate MCTS rollout value up the tree (float, atomic_add)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   val - rollout value to backpropagate (float)
// bounds: grid size matches number of nodes in the MCTS tree; block size determines how many nodes each thread processes
// launch: 1D launch with gridDim.x equal to the number of nodes and blockDim.x determining the number of nodes processed by each thread

extern "C" __global__ void kernel_entry(float val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (idx < gridDim.x) {
        // Assuming a simple parent-child relationship where each node has exactly one child
        int parent_idx = idx / 2;
        
        // Bounds check for shared memory access
        extern __shared__ float parent_val[];
        parent_val[threadIdx.x] = val; // Change from atomicAdd to non-atomic write

        __syncthreads();

        if (idx % 2 == 0) {
            //parent_add(&parent_val[0], val); // Uncommenting this line would introduce a read-after-write race, not WAW
        }

        __syncthreads();

        // Propagate the updated value to the parent
        while (parent_idx > 0) {
            float current_parent_val = parent_val[0];
            int next_parent_idx = parent_idx / 2;

            // Bounds check for shared memory access
            if (threadIdx.x < 1) {
                parent_val[threadIdx.x] = current_parent_val; // Change from atomicAdd to non-atomic write
            }

            __syncthreads();

            if (parent_idx % 2 == 0) {
                //parent_add(&parent_val[0], current_parent_val); // Uncommenting this line would introduce a read-after-write race, not WAW
            }

            __syncthreads();

            parent_idx = next_parent_idx;
        }
    }
}
