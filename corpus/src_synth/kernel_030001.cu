// task: Filter candidate edges for legalization using warp-level ballot for float data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: pointer to float array containing edge data
// bounds: data size must be multiple of 32 (warp size)
// launch: 1 block, 32 threads per block

__device__ bool legalize_edge(float a, float b) {
    // Example legalization condition: if a > b, return true
    return a > b;
}

extern "C" __global__ void kernel_entry(const float* data, char* legal_flags) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;

    // Bounds check
    if (idx >= 32 * gridDim.x) return;

    // Load edge data
    float a = data[idx * 3];
    float b = data[idx * 3 + 1];

    // Legalize edge
    bool is_legal = legalize_edge(a, b);

    // Store result in shared memory for ballot operation
    extern __shared__ char legal_flags_shared[];
    legal_flags_shared[threadIdx.x] = is_legal;

    if (threadIdx.x < 16) {  // Introduce divergence by limiting the barrier to half the block
        __syncthreads();
    }

    // Ballot operation to determine if any thread in the warp has a legal edge
    int ballot_mask = __ballot_sync(0xFFFFFFFF, is_legal);

    // Only one thread per warp writes to global memory
    if (threadIdx.x == 0) {
        legal_flags[idx] = ballot_mask != 0;
    }
}
