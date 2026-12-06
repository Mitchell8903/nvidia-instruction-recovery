// task: Prim's MST for dense matrix with `__shfl_down_sync` for min (float weights)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, float *weights, int *parent) {
    int tid = threadIdx.x;
    int pid = blockIdx.x;

    // Initialize parent and visited arrays
    if (tid == 0) {
        parent[pid] = -1; // No parent initially
    }
    __syncthreads();

    // Local variables for the algorithm
    float min_dist = INFINITY;
    int min_idx = -1;
    bool found = false;

    // Grid-stride loop to find minimum distance in each block
    for (int i = tid; i < n * n; i += blockDim.x) {
        if (weights[i] != 0.0f && parent[pid] == -1) {
            if (weights[i] < min_dist) {
                min_dist = weights[i];
                min_idx = i / n;
                found = true;
            }
        }
    }

    // Reduce across block to find global minimum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s && found) {
            float temp_dist = min_dist + __shfl_down_sync(0xFFFFFFFF, weights[min_idx * n + tid + s] - min_dist, s);
            int temp_idx = __shfl_down_sync(0xFFFFFFFF, min_idx, s);
            if (temp_dist < min_dist) {
                min_dist = temp_dist;
                min_idx = temp_idx;
            }
        }
    }

    // Write the minimum distance and index to shared memory
    extern __shared__ float shared_min_dist[];
    extern __shared__ int shared_min_idx[];
    if (tid == 0) {
        shared_min_dist[pid] = min_dist;
        shared_min_idx[pid] = min_idx + 1; // Out-of-bounds write
    }
    __syncthreads();

    // Reduce across block to find global minimum and index
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            float temp_dist = shared_min_dist[pid] + __shfl_down_sync(0xFFFFFFFF, shared_min_dist[pid + s] - shared_min_dist[pid], s);
            int temp_idx = __shfl_down_sync(0xFFFFFFFF, shared_min_idx[pid], s);
            if (temp_dist < shared_min_dist[pid]) {
                shared_min_dist[pid] = temp_dist;
                shared_min_idx[pid] = temp_idx;
            }
        }
    }

    // Write the global minimum distance and index to parent array
    if (tid == 0) {
        parent[shared_min_idx[pid]] = pid;
    }
}
