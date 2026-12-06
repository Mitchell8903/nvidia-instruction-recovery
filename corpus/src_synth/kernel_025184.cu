// task: General: Filter outliers from float data based on a distance threshold
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (input), n (number of elements), threshold (distance threshold)
// bounds: 0 <= n, 0 <= threshold
// launch: grid-stride loop, bounds checked

extern "C" __global__ void kernel_entry(float* data, int n, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float center = data[idx];
    for (long long i = 0; i < n; ++i) {
        if (i != idx) {
            __syncthreads();
            float diff = data[i] - center;
            // Removed the second __syncthreads()
            if (diff * diff > threshold * threshold) {
                data[i] = 0.0f;
            }
        }
    }
}
