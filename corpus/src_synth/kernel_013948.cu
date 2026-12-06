// task: Float 1D Downsampling by integer factor (filter then decimate)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: Input array; dst: Output array; factor: Downsampling factor
// bounds: src must be at least factor times larger than dst
// launch: grid size = (ceil(N / factor)), block size = 1

extern "C" __global__ void kernel_entry(const float* src, float* dst, int factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        long long src_idx = idx * factor;
        if (src_idx < gridDim.x * factor * blockDim.x) {
            dst[idx] = src[src_idx];
        }
    }
}
