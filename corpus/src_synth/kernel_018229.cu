// task: Normalize SIFT descriptor (float32, L2-norm, clamp values)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   desc - input SIFT descriptor of size 128 floats
// bounds: desc has at least 128 elements
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float *desc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128) return;

    float sumSq = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float v = desc[idx * 128 + i];
        sumSq += v * v;
    }

    __shared__ float sh_sum[32];
    int tid = threadIdx.x % 32;
    sh_sum[tid] = (tid < 32) ? sumSq : 0.0f;
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sh_sum[tid] += sh_sum[tid + s];
        }
    }

    float norm = sh_sum[0];
    if (norm == 0.0f) return;

    norm = fminf(1.0f, sqrtf(norm)); // clamp to L2-norm of 1
    for (int i = 0; i < 128; ++i) {
        desc[idx * 128 + i] *= 1.0f / norm;
    }
}
