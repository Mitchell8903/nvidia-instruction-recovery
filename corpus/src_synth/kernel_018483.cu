// task: Assemble detection results into a flattened array (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   results: input detection results (float), n_results: number of results, output: flattened array (float)
// bounds: n_results >= 0
// launch: gridDim.x * blockDim.x >= n_results

__device__ float safe_access(float* arr, int idx, int size) {
    return (idx >= 0 && idx < size) ? arr[idx] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* results, int n_results, float* output) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_results) return;

    // Assuming each result is a single float
    output[tid] = safe_access(results, tid, n_results);
}
