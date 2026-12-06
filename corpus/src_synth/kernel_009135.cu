// task: Find maximal unique matches (MUMs) using a suffix array (int, LCP array and intervals, specific length)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool is_valid_mum(int idx1, int idx2, const int* lcp_array, int lcp_len) {
    if (idx1 >= idx2 || idx1 + lcp_array[idx1] >= lcp_len) return false;
    if (idx2 + lcp_array[idx2] >= lcp_len) return false;
    return lcp_array[idx1] != 0 && lcp_array[idx2] != 0;
}

extern "C" __global__ void kernel_entry(int* suffix_array, int* lcp_array, int* mum_indices, int* mum_counts, const int sa_len, const int lcp_len, const int min_mum_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sa_len) return;

    int max_lcp1 = 0, max_lcp2 = 0, max_idx1 = -1, max_idx2 = -1;
    for (int i = idx; i < sa_len && lcp_array[i] >= min_mum_length; ++i) {
        if (lcp_array[i] > max_lcp1 || (lcp_array[i] == max_lcp1 && suffix_array[i] < suffix_array[max_idx1])) {
            max_lcp1 = lcp_array[i];
            max_idx1 = i;
        }
    }

    for (int i = idx; i >= 0 && lcp_array[i] >= min_mum_length; --i) {
        if (lcp_array[i] > max_lcp2 || (lcp_array[i] == max_lcp2 && suffix_array[i] < suffix_array[max_idx2])) {
            max_lcp2 = lcp_array[i];
            max_idx2 = i;
        }
    }

    bool found_mum1 = is_valid_mum(max_idx1, idx + 1, lcp_array, lcp_len);
    bool found_mum2 = is_valid_mum(idx - 1, max_idx2, lcp_array, lcp_len);

    if (found_mum1) {
        mum_indices[max_idx1] = max_idx1; // WAW data race here
    }

    if (found_mum2 && idx - 1 != max_idx2) {
        mum_indices[idx - 1] = idx - 1; // WAW data race here
    }
}
