// task: Direct sound propagation path calculation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* positions,
    const int* indices,
    const float speed_of_sound,
    const int num_positions,
    const int num_indices)
{
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_positions) return;

    const float* pos = &positions[index * 3];
    float dist = 0.0f;
    for (int i = 0; i < num_indices; ++i)
    {
        int idx = indices[i];
        const float* other_pos = &positions[idx * 3]; // Out-of-bounds read here
        float dx = pos[0] - other_pos[0 + 1]; // Shifted by +1
        float dy = pos[1] - other_pos[1];
        float dz = pos[2] - other_pos[2];
        dist += sqrtf(dx * dx + dy * dy + dz * dz);
    }
    output[index] = dist / speed_of_sound;
}
