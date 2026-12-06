// task: PageRank iteration for float scores (P_new[v] = sum(P_old[u]/deg[u]))
// injection_type: safe

// args:   P_old: input old page rank scores, out-degree array, n: number of nodes
// bounds: n > 0
// launch: grid stride loop over all nodes

#include <cuda_runtime.h>

__device__ float safeDiv(float num, float denom) {
    return (denom == 0.0f) ? 0.0f : num / denom;
}

extern "C" __global__ void kernel_entry(float *P_new, const float *P_old, const short *out_degree, int n) {
    long long v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v < n) {
        float sum = 0.0f;
        for (int u = 0; u < n; ++u) {
            if (out_degree[u] > 0) {
                sum += safeDiv(P_old[u], out_degree[u]);
            }
        }
        P_new[v] = sum * 0.85f + 0.15f / n;
    }
}
