// task: Find argmax of Q-values to select greedy action (float, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q_values: input array of Q-values, actions: output array of selected actions, n: number of elements in each block
// bounds: q_values and actions are aligned; 0 <= i < gridDim.x * blockDim.x
// launch: one thread per element

__device__ int argmax(float* q_values, int n) {
    int max_index = 0;
    float max_value = -1e9f;

    for (int i = 0; i <= n; ++i) { // Change from < to <=
        if (q_values[i] > max_value) {
            max_value = q_values[i];
            max_index = i;
        }
    }

    return max_index;
}

extern "C" __global__ void kernel_entry(float* q_values, int* actions, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        actions[idx] = argmax(q_values + idx * n, n);
    }
}
