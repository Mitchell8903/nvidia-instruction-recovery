// task: Calculate average base quality per read, `float` output.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   reads[] - input array of base quality scores, float[]
//         count - number of reads, int
// bounds: reads is not null, count > 0
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(float* reads, int count, float* output) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long idx = static_cast<long long>(tid) * count;

    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        if (idx + i >= count) break;
        sum += reads[idx + i];
    }

    __shared__ float shared_sum[256];
    int s_idx = threadIdx.x;
    shared_sum[s_idx] = sum;

    // Missing __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (s_idx < s) {
            shared_sum[s_idx] += shared_sum[s_idx + s];
        }
    }

    if (tid == 0) {
        output[blockIdx.x] = shared_sum[0] / count;
    }
}
