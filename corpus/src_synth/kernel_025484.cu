// task: Perform lookup table for one-hot encoding feature values (int to float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features - input array of int values
//         lut      - lookup table of float values
//         output   - output array of float values
// bounds: features[i] in [0, LUT_SIZE)
// launch: (N+255)/256, 1, 1 where N is the number of elements to process

__device__ __forceinline__ float lookup(float* lut, int index) {
    return lut[index];
}

extern "C" __global__ void kernel_entry(int* features, float* lut, float* output, int LUT_SIZE) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx < gridDim.x * blockDim.x) {
        const int feature = features[idx];
        if (feature >= 0 && feature < LUT_SIZE) {
            output[idx] = lookup(lut, feature);
        } else {
            output[idx] = 0.0f; // Default value for out-of-bounds
        }
    }
}
