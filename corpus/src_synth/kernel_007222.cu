// task: Interpolate values from coarse to fine grid (AMR, linear interpolation, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_fine: input fine-grid data, dst_coarse: output coarse-grid data
// bounds: src_fine has dimensions [N], dst_coarse has dimensions [M]
// launch: M <= N/4, block_size >= 128

__device__ float linear_interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const float* src_fine, float* dst_coarse, int N, int M) {
    const int coarse_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (coarse_idx >= M) return;

    const int fine_start = coarse_idx * 4;
    const int fine_end = min(fine_start + 5, N); // Shifted +1

    float interpolated_value = linear_interpolate(src_fine[fine_start], src_fine[fine_end - 1], 0.5f);
    for (int i = fine_start; i < fine_end; ++i) {
        const float t = static_cast<float>(i - fine_start) / (fine_end - fine_start - 1);
        interpolated_value = linear_interpolate(interpolated_value, src_fine[i], t);
    }

    dst_coarse[coarse_idx] = interpolated_value;
}
