// task: Decode B-format Ambisonics to a 5.1 speaker array (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   amb_data: float pointer to input B-format ambisonics data, layout [w, x, y, z]
// bounds: amb_data points to valid memory of size 4 floats per block, grid size multiple of blocks per 5.1 speakers
// launch: numBlocks = ceil(numSpeakers / 6) * 32

__device__ float3 b_to_3d(float w, float x, float y, float z) {
    float3 result;
    result.x = -w + (float)(-x * cosf(0.9553166181245097f) + y * sinf(0.9553166181245097f));
    result.y = 2 * w + (float)(-x * sinf(0.9553166181245097f) - y * cosf(0.9553166181245097f));
    result.z = (float)(-z * cosf(0.7853981633974483f) + y * sinf(0.7853981633974483f));
    return result;
}

extern "C" __global__ void kernel_entry(float* amb_data, float* speaker_data, int numSpeakers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numSpeakers) {
        int b_index = (idx / 6) * 4; // Each block processes 3 speakers
        int speaker_offset = idx % 6;

        float w = amb_data[b_index];
        float x = amb_data[b_index + 1];
        float y = amb_data[b_index + 2];
        float z = amb_data[b_index + 3];

        float3 pos = b_to_3d(w, x, y, z);

        // Race condition: Missing __syncthreads()
        speaker_data[idx * 3] = pos.x;
        speaker_data[idx * 3 + 1] = pos.y;
        speaker_data[idx * 3 + 2] = pos.z;
    }
}
