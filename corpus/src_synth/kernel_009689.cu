// task: Compute the cumulative intensity for a range of m/z values (float, prefix sum on sorted data)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_mz: pointer to array of m/z values (size n)
//         output_intensity: pointer to array to store cumulative intensity (size n)
// bounds: input_mz and output_intensity arrays are pre-allocated with size n
// launch: grid-stride loop, linear memory access

__device__ float accumulate(float value) {
    __shared__ float s_accum[256];
    int tid = threadIdx.x;
    s_accum[tid] = value;
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            s_accum[tid - s] += s_accum[tid];
        }
        __syncthreads();
    }

    return tid == 0 ? s_accum[0] : 0;
}

extern "C" __global__ void kernel_entry(const float* input_mz, float* output_intensity, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize cumulative intensity to 0
    output_intensity[idx] = 0.0f;

    // Accumulate intensity for each m/z value
    __syncthreads();
    float accumulated_value = accumulate(input_mz[idx]);
    __syncthreads();

    // Store the result in the output array
    if (threadIdx.x == 0) {
        atomicAdd(&output_intensity[idx], accumulated_value);
    }
}
