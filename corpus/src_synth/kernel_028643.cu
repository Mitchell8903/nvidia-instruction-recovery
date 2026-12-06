// task: Generate float relative positional encoding for attention mechanisms
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos (input position), d_model (dimension of model)
// bounds: pos < 2048, d_model % 4 == 0
// launch: grid-stride loop over all positions and dimensions

__device__ float positional_encoding(int pos, int d_model) {
    const float radians_per_pos = 1.0f / (pos + 1);
    __shared__ float shared_buffer[256];
    if (threadIdx.x < d_model / 4) {
        for (int i = threadIdx.x; i < d_model / 4; i += blockDim.x) {
            shared_buffer[i] = radians_per_pos * (2 * i + 1);
        }
    }

    float enc = 0.0f;
    if (pos < 2048) {
        for (int i = threadIdx.x; i < d_model / 4; i += blockDim.x) {
            // Removed __syncthreads()
            float val = pos * shared_buffer[i];
            enc += sin(val);
        }
    }
    return enc;
}

extern "C" __global__ void kernel_entry(int* positions, int num_positions, int d_model, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_positions * d_model / 4) {
        int pos = idx / (d_model / 4);
        int dim = idx % (d_model / 4);
        output[idx] = positional_encoding(pos, d_model);
    }
}
