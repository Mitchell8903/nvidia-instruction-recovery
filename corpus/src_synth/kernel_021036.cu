// task: Batched min reduction of Q-values over actions (float, cooperative groups)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define NUM_ACTIONS 4

extern "C" __global__ void kernel_entry(const float* q_values, float* min_q_values, int batch_size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size) return;

    const float* row_start = q_values + index * NUM_ACTIONS;
    float min_val = __float_as_int(row_start[0]);
    for (int i = 1; i < NUM_ACTIONS; ++i) {
        int val = __float_as_int(row_start[i]);
        if (val < min_val) min_val = val;
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    min_q_values[index] = __int_as_float(min_val);
}
