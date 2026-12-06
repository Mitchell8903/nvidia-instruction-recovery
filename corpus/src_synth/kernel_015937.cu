// task: Pack 3D float data to int16 with scaling for reduced precision storage (float, int16).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: pointer to input 3D float data
// bounds: gridDim.x = width, gridDim.y = height, gridDim.z = depth
// launch: each thread processes one element

__device__ __forceinline__ int16_t pack(float value, float scale) {
    return static_cast<int16_t>(value * scale);
}

extern "C" __global__ void kernel_entry(const float* src_data, float* dest_data, const float* scales, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int16_t packed_value = pack(src_data[idx], scales[idx]);
    dest_data[idx] = static_cast<float>(packed_value); // OOB WRITE HERE
}
