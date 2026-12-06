// task: Traverse BVH using `__popc` for branchless bit manipulation (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   idx - int - current node index
// bounds: 0 <= idx < num_nodes
// launch: grid-stride loop; linearly indexed
extern "C" __global__ void kernel_entry(int* nodes, int* indices, int num_nodes) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_nodes) return;

    int idx = tid;
    while (nodes[idx] != -1) { // Assuming -1 is a leaf node
        __int32_t bits = nodes[idx];
        int child_idx = __popc(bits);
        if (child_idx % 2 == 0) {
            __syncthreads(); // Divergent barrier
        }
        idx = indices[child_idx];
    }
}
