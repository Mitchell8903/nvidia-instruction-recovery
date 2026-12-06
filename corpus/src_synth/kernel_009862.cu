// task: Generate a list of all theoretical fragments of a protein (float, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* fragments, float* distances, int num_fragments, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_fragments * batch_size) return;

    int fragment_idx = idx / batch_size;
    int batch_id = idx % batch_size;

    __shared__ float shared_distances[128];
    shared_distances[threadIdx.x] = distances[idx];
    __syncthreads();

    for (int j = 0; j <= num_fragments; ++j) { // Out-of-bounds read
        if (j != fragment_idx && shared_distances[j] < fragments[idx]) {
            return;
        }
    }

    fragments[idx] = shared_distances[fragment_idx];
}
