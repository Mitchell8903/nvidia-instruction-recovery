// task: Batched Connected Components label propagation (int labels)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input edge list of shape [E, 2], where E is the number of edges
//         labels: input/output array of shape [V] containing current component labels for each node V
// bounds: src[0:E, :] and labels[0:V] are valid; no self-edges; directed graph allowed
// launch: grid-stride loop over all nodes V

__device__ __forceinline__ int find_label(int v, int* labels) {
    while (labels[v] != v) {
        v = labels[v];
    }
    return v;
}

extern "C" __global__ void kernel_entry(const int* src, int* labels, int E, int V) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (v >= V) {
        return;
    }

    for (int e = 0; e < E; ++e) {
        int u = src[e * 2];
        int w = src[e * 2 + 1];

        if (u == v || w == v) {
            continue;
        }

        int lu = find_label(u, labels);
        int lw = find_label(w, labels);

        if (lu != lw) {
            // Removed the first __syncthreads()
            if (labels[v] == lu) {
                labels[v] = lw;
            }
            __syncthreads();
        }
    }
}
