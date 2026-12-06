// task: JPEG2000 Tier-1 decoding: refinement pass for code block (context-based decoding)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in_data, int width, int height, char* ref_blocks, int num_ref_blocks) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    // Example context-based decoding operation
    char refinement_value = 0;
    for (int i = 0; i < num_ref_blocks; ++i) {
        const long long ref_idx = y * width + x - ref_blocks[i];
        if (ref_idx >= 0 && ref_idx < width * height) {
            refinement_value += in_data[ref_idx];
        }
    }

    // Removed __syncthreads()
    in_data[idx] += static_cast<char>(refinement_value);
}
