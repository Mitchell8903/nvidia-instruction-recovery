// task: CC label propagation with cooperative groups (int label)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* offsets, int* indices, int nNodes, int nEdges) {
    __shared__ int shared_labels[256];
    
    long long gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid < nNodes) {
        shared_labels[threadIdx.x] = labels[gid];
        __syncthreads();
        
        for (int e = offsets[gid]; e < offsets[gid + 1]; ++e) {
            int neighbor_id = indices[e];
            if (neighbor_id >= 0 && neighbor_id < nNodes) {
                // WAW race vulnerability: plain write instead of atomic operation
                labels[neighbor_id] = shared_labels[threadIdx.x];
            }
        }
    }
}
