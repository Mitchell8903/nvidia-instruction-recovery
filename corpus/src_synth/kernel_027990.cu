// task: Stereo spreader (float, applying Haas effect using short delays)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input signal, dst_l: left output buffer, dst_r: right output buffer, delay_samples: delay in samples for right channel
// bounds: 0 <= src[i] < 1.0, delay_samples > 0, dst_l and dst_r are large enough to hold the output
// launch: grid-stride loop, block size of 256

__device__ float clamp(float val) {
    return max(0.0f, min(val, 1.0f));
}

extern "C" __global__ void kernel_entry(float* src, float* dst_l, float* dst_r, int delay_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = gridDim.x * blockDim.x;

    __shared__ float delayed_sample;

    if (idx < delay_samples) {
        delayed_sample = 0.0f;
    }

    __syncthreads();

    for (; idx < N; idx += blockDim.x * gridDim.x) {
        if (idx >= delay_samples) {
            dst_r[idx] = src[idx - delay_samples];
        } else {
            dst_r[idx] = delayed_sample;
        }

        dst_l[idx] = src[idx];

        if (idx == 0) {
            delayed_sample = src[N - 1];
        }
    }
}
