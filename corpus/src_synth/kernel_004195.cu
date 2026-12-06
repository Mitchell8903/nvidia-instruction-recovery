// task: Community Detection Label Propagation iteration (int labels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   labels: int*, new_labels: int*
// bounds: N is number of nodes, max_neighbors_per_node is maximum number of neighbors for any node
// launch: grid-stride loop over nodes

__device__ void propagateLabels(int* labels, int* new_labels, int node, const int* offsets, const int* neighbors) {
    int offset = offsets[node];
    int degree = offsets[node + 1] - offset;
    if (degree > 0) {
        int label_count[256] = {0};
        for (int i = 0; i <= degree; ++i) { // Shift write index by +1
            int neighbor = neighbors[offset + i];
            atomicAdd(&label_count[labels[neighbor]], 1);
        }
        int max_count = -1;
        int max_label = labels[node];
        for (int label = 0; label < 256; ++label) {
            if (label_count[label] > max_count) {
                max_count = label_count[label];
                max_label = label;
            }
        }
        new_labels[node] = max_label;
    } else {
        new_labels[node] = labels[node];
    }
}

extern "C" __global__ void kernel_entry(int* labels, int* new_labels, long long N, const int* offsets, const int* neighbors) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        propagateLabels(labels, new_labels, static_cast<int>(i), offsets, neighbors);
    }
}
