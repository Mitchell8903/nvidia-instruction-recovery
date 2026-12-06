// task: RMS Normalization (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_rms(float *data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i] * data[i];
    }
    return sqrtf(sum / size);
}

extern "C" __global__ void kernel_entry(float *data, int size, float *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    float rms = compute_rms(data, size);
    output[idx] = data[idx]; // Removed atomicity and serialization
}
