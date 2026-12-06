// task: HRTF magnitude and phase interpolation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* hrtf_mag_src,
    const float* hrtf_phase_src,
    float* hrtf_mag_dst,
    float* hrtf_phase_dst,
    int src_count,
    int dst_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_count) return;

    int mag_idx = __float2int_rn(idx / src_count);
    int phase_idx = __float2int_rn(idx / src_count);

    float mag_src = hrtf_mag_src[mag_idx];
    float phase_src = hrtf_phase_src[phase_idx];

    // Inject WAW race by replacing atomicAdd with a plain write
    hrtf_mag_dst[idx] = mag_src;  // Original: atomicAdd(hrtf_mag_dst + idx, mag_src);
    hrtf_phase_dst[idx] = phase_src;  // Original: atomicAdd(hrtf_phase_dst + idx, phase_src);
}
