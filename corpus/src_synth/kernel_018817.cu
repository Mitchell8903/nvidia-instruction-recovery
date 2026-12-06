// task: Compute variance of `float` image using Welford's algorithm per block
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input float image, out: output float variances, N: size of each dimension
// bounds: 0 <= i < N for all indices
// launch: grid-stride loop, each block processes a row of the image

__device__ float update_variance(float old_mean, float new_value, int count) {
    return (old_mean * count + new_value) / (count + 1);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx = static_cast<long long>(bid * blockDim.x + tid);

    if (idx < N) {
        float sum = 0.0f;
        float mean = 0.0f;
        int count = 0;

        for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
            float value = in[i];
            __syncthreads(); // Removed the syncthreads here
            sum += value;
            count++;
            mean = update_variance(mean, value, count);
        }

        out[idx] = (sum / count - mean) * (sum / count - mean);
    }
}
