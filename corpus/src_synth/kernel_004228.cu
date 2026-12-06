// task: Graph property calculation: clustering coefficient per node (float coeff)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n - number of nodes, edges - edge list, out_degrees - output array for clustering coefficients
// bounds: 0 <= n < INT_MAX, edges[i] is a valid node index
// launch: at least one block per node

extern "C" __global__ void kernel_entry(int n, const int* edges, int* out_degrees) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int degree = 0;
    for (int i = idx; i < n * n; i += n) { // grid-stride loop
        if (edges[i] == -1) break; // end of list marker
        degree++;
    }

    out_degrees[idx] = degree;
}
