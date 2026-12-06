// task: PageRank with custom convergence criteria (float ranks)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define NUM_THREADS 256

extern "C" __global__ void kernel_entry(float* in_ranks, float* out_ranks, float damping_factor, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float new_rank = 0.0f;
    for (int i = 0; i < num_nodes; ++i) {
        if (in_ranks[i] > 0.0f) {
            new_rank += in_ranks[i] / num_nodes * damping_factor;
        }
    }

    __shared__ float shared_ranks[NUM_THREADS];
    int smem_idx = threadIdx.x % NUM_THREADS;
    shared_ranks[smem_idx] = new_rank;

    for (int stride = NUM_THREADS / 2; stride > 0; stride >>= 1) {
        if (smem_idx < stride) {
            shared_ranks[smem_idx] += shared_ranks[smem_idx + stride];
        }
    }

    __syncthreads(); // Missing syncthreads here

    if (smem_idx == 0) {
        out_ranks[idx] = shared_ranks[0];
    }
}
