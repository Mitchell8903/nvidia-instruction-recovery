// task: PageRank with int8 initial ranks (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of nodes
// bounds: N > 0
// launch: N grid size, 1 block per thread

extern "C" __global__ void kernel_entry(int8_t *ranks_in, float *ranks_out, const float *adj_matrix, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float rank_sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (adj_matrix[idx * N + i] != 0) {
            int8_t in_rank = ranks_in[i];
            rank_sum += ((float)in_rank) / adj_matrix[i * N + idx];
        }
    }

    // Remove the syncthreads() here to introduce a WAR race
    ranks_out[idx] = rank_sum; // Move this line before the next read
}
