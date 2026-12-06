// task: Network flow push-relabel algorithm push phase (float flow)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   s - source node index (int)
//         t - sink node index (int)
//         n - number of nodes (int)
//         c - capacity matrix (float*), layout is c[src * n + dst] (float*)
//         f - flow matrix (float*), layout is f[src * n + dst] (float*)
//         e - excess matrix (float*), layout is e[node] (float*)
// bounds: 0 <= s, t < n
//         0 <= src, dst < n for c and f matrices
// launch: grid stride loop over all nodes except source and sink
extern "C" __global__ void kernel_entry(int s, int t, int n, float* c, float* f, float* e) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node == s || node == t) return;

    extern __shared__ float shared_f[];
    float* shared_e = &shared_f[0];
    
    // Initialize excess for the current node
    shared_e[node] = e[node];
    __syncthreads();

    while (true) {
        if (shared_e[node] <= 0.0f) break;

        int dst;
        float send = -1.0f;
        
        // Find a neighboring node with positive residual capacity and excess
        for (dst = 0; dst < n; ++dst) {
            if (c[node * n + dst] > f[node * n + dst]) {
                if (send == -1.0f || shared_e[dst] > send) {
                    send = shared_e[dst];
                    break;
                }
            }
        }

        // If no such neighbor exists, the node is preflow
        if (dst == n) continue;

        // Send flow to the neighboring node
        f[node * n + dst] += send;  // Out-of-bounds read here: dst could be equal to n
        f[dst * n + node] -= send;
        shared_e[node] -= send;
        shared_e[dst] += send;

        __syncthreads();
    }
}
