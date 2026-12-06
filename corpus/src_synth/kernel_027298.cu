// task: Vector quantization of 4x4 image blocks (float, fixed codebook lookup)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input 4x4 image block as a float array
// bounds: data is at least 16 floats long
// launch: grid and block sizes should match the dimensions of the image block (1, 1)

extern "C" __global__ void kernel_entry(float *data, const float *codebook, int codebook_size, float *output) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 16) return;

    // Initialize minimum distance and corresponding index
    float min_distance = __FLT_MAX__;
    int best_index = -1;

    // Load data block
    __shared__ float shared_data[16];
    shared_data[idx] = data[idx];

    // Compute distances with codebook
    for (int i = 0; i < codebook_size; ++i) {
        float distance = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float diff = shared_data[j] - codebook[i * 16 + j];
            distance += diff * diff;
        }
        if (distance < min_distance) {
            min_distance = distance;
            best_index = i;
        }
    }

    // Store the result
    output[idx] = static_cast<float>(best_index);
}
