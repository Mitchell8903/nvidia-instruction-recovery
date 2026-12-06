// task: Apply local search to the global best path (3-opt, float).
// injection_type: oob_read

#include <cuda_runtime.h>

#define N 1024

extern "C" __global__ void kernel_entry(float* paths, float* best_path, int* indices, int n_paths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_paths) return;

    float current_best_distance = best_path[idx];
    int best_i = -1, best_j = -1, best_k = -1;

    for (int i = 0; i < N; ++i) {
        for (int j = i + 2; j < N; ++j) {
            for (int k = j + 2; k <= N; ++k) { // Change <= to <
                float distance = paths[idx * N * N + indices[i] * N + indices[j]] +
                                 paths[idx * N * N + indices[k] * N + indices[(i + 1) % N]];
                if (distance < current_best_distance) {
                    current_best_distance = distance;
                    best_i = i;
                    best_j = j;
                    best_k = k;
                }
            }
        }
    }

    __shared__ float shared_distance[N];
    int shared_idx = threadIdx.x;
    shared_distance[shared_idx] = current_best_distance;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (shared_idx < stride && shared_idx + stride < N) {
            if (shared_distance[shared_idx] > shared_distance[shared_idx + stride]) {
                shared_distance[shared_idx] = shared_distance[shared_idx + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && shared_distance[0] < current_best_distance) {
        best_path[idx] = shared_distance[0];
    }
}
