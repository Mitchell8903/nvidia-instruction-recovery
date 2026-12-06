// task: Generate seeds for Minimap2-style alignment (int, sub-sampling, fixed stride)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   query_len: int, reference_len: int, stride: int, seed_buffer: char*
// bounds: query_len > 0, reference_len > 0, stride > 0, seed_buffer size >= (query_len / stride + 1) * reference_len
// launch: gridDim.x = ceil(query_len / blockDim.x), blockDim.x = any positive integer

extern "C" __global__ void kernel_entry(int query_len, int reference_len, int stride, char* seed_buffer) {
    const long long query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= query_len) return;

    for (int ref_idx = 0; ref_idx < reference_len; ++ref_idx) {
        const int offset = (query_idx / stride) * reference_len + ref_idx;
        seed_buffer[offset] = threadIdx.x % 2 ? 1 : 2; // WAW data race injection
    }
}
