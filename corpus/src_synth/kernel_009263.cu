// task: Find all exact matches of a small query sequence in a reference, `char` array.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char* ref - reference array, char* query - query array, int ref_len - length of reference array, int query_len - length of query array
// bounds: ref_len >= query_len > 0
// launch: grid stride loop; ref_len and query_len must be positive

__device__ bool compare_chars(const char* ref, const char* query, int len) {
    for (int i = 0; i < len; ++i) {
        if (ref[i] != query[i]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(char* ref, char* query, int ref_len, int query_len, int* matches) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ref_len - query_len + 1) return;

    bool match = compare_chars(ref + idx, query, query_len); // Read phase
    __syncthreads(); // Missing barrier here
    if (match) {
        atomicAdd(matches, 1);
    }
}
