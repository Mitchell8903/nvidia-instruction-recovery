// task: Fused liftering and output scaling for 20 half MFCCs
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data[input size], scale_factor[1]
// bounds: input_size >= 1, scale_factor is a single float value
// launch: 1 block of threads, 20 threads per block

__device__ __forceinline__ float lifter(float coeff) {
    return coeff * (1.0f + 28.0f / 4096.0f);
}

extern "C" __global__ void kernel_entry(const short* in_data, float scale_factor, float* out_data) {
    const int idx = threadIdx.x;
    if (idx >= 20) return;

    long long global_idx = idx;
    if (global_idx < 20) {
        float value = static_cast<float>(in_data[idx]) / 32768.0f; // Scale to [-1, 1]
        __syncthreads(); // Add synchronization barrier here
        value *= scale_factor; // Apply scaling
        value = lifter(value); // Apply liftering
        out_data[idx] = value;
    }
}
