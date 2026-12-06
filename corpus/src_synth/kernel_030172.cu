// task: Manage an active face list for legalization using CUB device scan (float indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_indices: input float indices, out_indices: output float indices, active_mask: active face mask, num_faces: number of faces
// bounds: in_indices is 1D array, out_indices and active_mask are 1D arrays with size equal to num_faces
// launch: Grid-stride loop for parallel execution

extern "C" __global__ void kernel_entry(float* in_indices, float* out_indices, char* active_mask, int num_faces) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_faces) return;

    if (active_mask[index]) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        out_indices[index] = in_indices[index];
    } else {
        out_indices[index] = -1.0f; // Assuming -1 is a valid sentinel value
    }
}
