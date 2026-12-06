// task: Extract hard-clipped segments from BAM reads.
// injection_type: safe

#include <cuda_runtime.h>

#define MAX_SEGMENTS 1024

__device__ void extract_segment(const char* read_data, int read_len, int clip_start, int clip_end, char* output) {
    for (int i = clip_start; i <= clip_end && i < read_len; ++i) {
        if (output[i - clip_start] != '\0') continue;
        output[i - clip_start] = read_data[i];
    }
}

extern "C" __global__ void kernel_entry(const char* reads, const int* lengths, int* starts, int* ends, char* outputs, int num_reads) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_reads) return;

    const char* read_data = &reads[tid];
    int read_len = lengths[tid];
    int clip_start = starts[tid];
    int clip_end = ends[tid];

    if (clip_start < 0 || clip_end >= read_len || clip_start > clip_end) {
        return;
    }

    extract_segment(read_data, read_len, clip_start, clip_end, outputs + tid * MAX_SEGMENTS);
}
