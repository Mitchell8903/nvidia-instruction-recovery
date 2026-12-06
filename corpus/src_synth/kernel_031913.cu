// task: Update vehicle states using gather-scatter operations (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_state: source state data, float* in
//         dst_state: destination state data, float* out
//         indices: index mapping for gathering/scattering, int*
//         n_elements: number of elements to process, int
// bounds: src_state and dst_state must be at least n_elements * sizeof(float)
// launch: 1D grid with block size that fits n_elements
extern "C" __global__ void kernel_entry(float* src_state, float* dst_state, int* indices, int n_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    const int gather_idx = indices[idx];
    if (gather_idx < 0 || gather_idx >= n_elements) return;

    __shared__ float shared_state[256];
    shared_state[threadIdx.x] = src_state[gather_idx];
    // Removed the synchronization barrier here
    dst_state[idx] = shared_state[threadIdx.x];
}
