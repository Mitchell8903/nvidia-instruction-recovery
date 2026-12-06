// task: Evaluate BDPT (Bi-directional Path Tracing) path weights (float, path merging)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* path_weights, int* path_merge_indices, float* emission_values, float* reflectance_values, float* transmission_values, int num_paths) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= num_paths) {
        return;
    }

    // Initialize path weight
    __shared__ float shared_weights[256];
    shared_weights[tid] = 1.0f;
    __syncthreads();

    for (int i = 1; i < bid + 1; ++i) {
        int merge_index = path_merge_indices[bid - i];
        if (merge_index != -1 && merge_index < num_paths) {
            shared_weights[tid] *= emission_values[merge_index] * reflectance_values[merge_index] * transmission_values[merge_index];
            __syncthreads();
        }
    }

    // Write the result back to global memory
    path_weights[bid] = shared_weights[tid];
}
