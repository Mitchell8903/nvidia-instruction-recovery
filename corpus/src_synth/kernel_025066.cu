// task: Hierarchical: Calculate distance between two clusters of unequal sizes (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1 - pointer to the first cluster's data
//         n1 - number of elements in the first cluster
//         p2 - pointer to the second cluster's data
//         n2 - number of elements in the second cluster
// bounds: n1, n2 >= 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(const float* p1, int n1, const float* p2, int n2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 * n2) return;

    int i = idx / n2;
    int j = idx % n2;

    float dist = 0.0f;
    for (int k = 0; k < 3; ++k) {
        dist += (p1[i * 3 + k] - p2[j * 3 + k]) * (p1[i * 3 + k] - p2[j * 3 + k]);
    }

    __shared__ float shared_dist[256];
    int tid = threadIdx.x;
    shared_dist[tid] = dist;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_dist[tid] += shared_dist[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&dist, shared_dist[0]);
    }
}
