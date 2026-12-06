// task: Phase alignment of stereo channels using cross-correlation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_l: left channel input signal, in_r: right channel input signal,
//         out: output aligned phase shift, len: length of the signals
// bounds: len > 0, in_l and in_r are at least len elements long
// launch: grid size: (1,), block size: (len,)
extern "C" __global__ void kernel_entry(float* in_l, float* in_r, float* out, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len) return;

    float max_corr = 0.0f;
    int max_shift = 0;

    for (int shift = -len + 1; shift < len; ++shift) {
        float corr = 0.0f;
        for (int i = 0; i < len; ++i) {
            if (idx + shift >= 0 && idx + shift < len) {
                corr += in_l[idx] * in_r[idx + shift];
            }
        }
        __syncthreads(); // Remove this barrier to introduce WAR
        if (corr > max_corr) {
            max_corr = corr;
            max_shift = shift;
        }
    }

    out[0] = max_shift;
}
