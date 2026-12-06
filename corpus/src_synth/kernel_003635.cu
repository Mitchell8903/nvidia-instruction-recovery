// task: CC initial labeling for graph vertices (int labels)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_labels: input label data, out_labels: output label data, vertex_count: number of vertices
// bounds: vertex_count > 0
// launch: grid-stride loop over all vertices

extern "C" __global__ void kernel_entry(int* in_labels, int* out_labels, int vertex_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= vertex_count) {  // Modified to introduce OOB read
        out_labels[idx] = in_labels[idx];
    }
}
