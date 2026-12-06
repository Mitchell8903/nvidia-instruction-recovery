// task: Generate a list of precursor m/z and RT for all detected features (float, batched extraction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* precursor_mz, 
    const float* retention_time, 
    float* output_precursor_mz,
    float* output_retention_time,
    int num_features,
    int batch_size)
{
    const int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature_idx >= num_features) return;

    const int batch_offset = feature_idx * batch_size;
    for (int i = 0; i < batch_size; ++i) {
        output_precursor_mz[batch_offset + i] = precursor_mz[feature_idx];
        output_retention_time[batch_offset + i] = retention_time[feature_idx];
    }
}
