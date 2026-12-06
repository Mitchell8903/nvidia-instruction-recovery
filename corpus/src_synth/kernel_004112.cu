// task: CC label propagation convergence check (bool changed)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   labels_in [input labels], labels_out [output labels], num_nodes [number of nodes]
// bounds: 0 <= labels_in[i] < num_labels, 0 <= labels_out[i] < num_labels for all i
// launch: grid-stride loop over nodes

__device__ bool check_convergence(char* labels_in, char* labels_out, int num_nodes) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long gid = (long long)bid * blockDim.x + tid;

    if (gid >= num_nodes) return false;

    __shared__ char shared_labels[256];
    shared_labels[tid] = labels_out[gid]; // Removed __syncthreads()
    // __syncthreads(); // Uncomment to fix the race

    return shared_labels[tid] == labels_in[gid];
}

extern "C" __global__ void kernel_entry(char* labels_in, char* labels_out, int num_nodes) {
    bool changed = false;
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < num_nodes; i += blockDim.x * gridDim.x) {
        if (labels_in[i] != labels_out[i]) {
            changed = true;
            break;
        }
    }
}
