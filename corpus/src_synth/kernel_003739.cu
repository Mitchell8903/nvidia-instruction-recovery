// task: Kruskal's MST edge sort using `thrust::sort` (float weights)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   edges - input array of edges, each edge is a struct with src, dest, weight
// bounds: edges size is at least 2 and is a multiple of blockDim.x * gridDim.x
// launch: any valid CUDA launch configuration

struct Edge {
    int src;
    int dest;
    float weight;
};

extern "C" __global__ void kernel_entry(Edge* edges, int num_edges) {
    extern __shared__ float shared_weights[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= num_edges) { // Out-of-bounds READ introduced here
        shared_weights[tid] = edges[i].weight;
    } else {
        shared_weights[tid] = __FLT_MAX__;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < num_edges) {
            if (shared_weights[tid] > shared_weights[tid + s]) {
                shared_weights[tid] = shared_weights[tid + s];
                edges[i].weight = edges[i + s].weight;
                edges[i].src = edges[i + s].src;
                edges[i].dest = edges[i + s].dest;
            }
        }
        __syncthreads();
    }

    if (tid == 0 && i < num_edges) {
        edges[i].weight = shared_weights[tid];
    }
}
