// task: CC label propagation using shared memory for component labels (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* distances, int* new_labels, int num_nodes) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const long long gid = bid * bsz + tid;

    if (gid >= num_nodes) return;

    __shared__ int shared_labels[512];
    shared_labels[tid] = labels[gid];
    __syncthreads();

    int min_distance = distances[gid];
    int min_label = shared_labels[tid];

    for (int offset = 1; offset < bsz; offset *= 2) {
        if (tid + offset < bsz) {
            int other_label = shared_labels[tid + offset]; // Out-of-bounds write here
            int other_distance = distances[gid + offset];
            if (other_distance < min_distance || (other_distance == min_distance && other_label < min_label)) {
                min_distance = other_distance;
                min_label = other_label;
            }
        }
        __syncthreads();
    }

    new_labels[gid] = min_label;
}
