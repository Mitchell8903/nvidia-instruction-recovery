// task: Determine the node with highest desirability for a greedy choice (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* desirability, float* result, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float max_desirability = -1.0f;
    int max_node = -1;

    for (long long i = 0; i <= num_nodes; ++i) { // oob write: change '<' to '<='
        if (desirability[i] > max_desirability) {
            max_desirability = desirability[i];
            max_node = i;
        }
    }

    result[0] = max_node;
}
