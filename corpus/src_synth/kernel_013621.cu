// task: Multi-energy CT material decomposition, float, backprojection of basis materials, atomic accumulation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data(float): input projection data, d_size(int): size of projection data, 
// bounds: 0 <= i < d_size
// launch: (d_size + 255) / 256

__device__ float safe_access(const float* arr, int idx, int size) {
    return (idx >= 0 && idx < size) ? arr[idx] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* out, const float* src_data, int d_size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= d_size) return;

    out[idx + 1] = safe_access(src_data, idx, d_size); // Injection: Shift write index by +1
}
