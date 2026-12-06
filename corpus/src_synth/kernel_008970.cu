// task: Calculate approximate string matching using bit-vector algorithm (int, fixed length patterns)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pattern: pointer to pattern bit vector
//         text:    pointer to input text
//         result:  pointer to output array of matches
// bounds: pattern size <= 128, text length multiple of warpSize
// launch: at least one block per warp

extern "C" __global__ void kernel_entry(const int* pattern, const char* text, int* result) {
    const int pattern_size = 128; // Fixed pattern size
    const int text_length = blockDim.x * gridDim.x * sizeof(char); // Total text length

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= text_length) return;

    const char* text_ptr = &text[tid];
    int match_count = 0;

    for (int i = 0; i <= text_length - pattern_size; i++) {
        bool is_match = true;
        for (int j = 0; j < pattern_size; j++) {
            if ((pattern[j] & (1 << j)) != (*text_ptr++ & (1 << j))) {
                is_match = false;
                break;
            }
        }
        match_count += is_match;
    }

    __shared__ int shared_match[32];
    int lane_id = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    // Reduce matches within warp
    for (int stride = 16; stride > 0; stride /= 2) {
        if (lane_id < stride) {
            match_count += __shfl_xor_sync(0xFFFFFFFF, match_count, lane_id, warpSize);
        }
    }

    // Write result to shared memory
    if (lane_id == 0) {
        shared_match[warp_id] = match_count;
    }
    if (tid < blockDim.x - 1) { // Introduce barrier divergence
        __syncthreads();
    }

    // Reduce matches across warps
    if (warp_id == 0) {
        for (int i = 1; i < blockDim.x / warpSize; i++) {
            match_count += shared_match[i];
        }
    }

    // Write final result to global memory
    if (tid == 0) {
        result[blockIdx.x] = match_count;
    }
}
