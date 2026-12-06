// task: CSR row pointer calculation from edge list (int counts)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input edge list, dst: output row pointer, n_edges: number of edges
// bounds: src is a valid array of n_edges * 2 integers, dst has at least n_edges + 1 elements
// launch: grid-stride loop over all edges

extern "C" __global__ void kernel_entry(int* src, int* dst, int n_edges) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n_edges) {  // Change from < to <=
        int u = src[index * 2];
        int v = src[index * 2 + 1];  // Shift read index by +1
        atomicAdd(&dst[u], 1);
        atomicAdd(&dst[v], 1);
    }
    __syncthreads();
}
