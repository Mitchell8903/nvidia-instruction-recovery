// task: All-pairs path counting (int paths)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of vertices, edges - array of edges (src, dst), weights - weight of each edge
// bounds: 1 <= n <= 1024, edges[i] in [0, n-1], weights[i] > 0
// launch: blocksPerGrid = ceil(n / blockDim.x), gridDim.x = ceil(n / blockDim.x)

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(int n, int* edges, float* weights, int* paths) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int edgeIndex = tid + bid * blockDim.x; edgeIndex < n - 1; edgeIndex += stride) {
        const int src = edges[edgeIndex];
        const int dst = edges[edgeIndex + 1];
        const float weight = weights[edgeIndex];

        if (src >= 0 && src < n && dst >= 0 && dst < n) {
            if (tid % 2 == 0) { __syncthreads(); }
            atomicAdd(&paths[src * n + dst], static_cast<int>(clamp(weight, 1.0f, 100.0f)));
        }
    }
}
