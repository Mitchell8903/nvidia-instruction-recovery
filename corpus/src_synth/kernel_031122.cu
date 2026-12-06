// task: Batched scatter of non-uniform samples to multiple traces, single precision, atomicAdd
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: float* - input data array
//         indices: int*  - indices array
//         counts: int*   - counts array (number of elements per trace)
//         traces: int    - total number of traces
// bounds: src_data, indices, and counts are valid for all threads
// launch: grid-stride loop over traces; block size determined by caller

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(const float* src_data, int* indices, int* counts, float* trace_out, int traces) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= traces) return;

    int total_elements = 0;
    for (int i = 0; i < tid; ++i) {
        total_elements += counts[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < counts[tid]; ++i) {
        int idx = indices[total_elements + i] + 1; // Shift index by +1
        if (idx >= 0 && idx < traces) { // Bounds check remains the same
            sum += src_data[total_elements + i];
        }
    }

    trace_out[tid] = atomicAdd(&trace_out[tid], sum);
}
