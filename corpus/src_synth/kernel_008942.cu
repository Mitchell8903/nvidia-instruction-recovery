// task: Generation of maximal exact matches (MEMs) on a sparse suffix array (int, batched queries)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   sa - input sparse suffix array (int*), qs - query strings (char**), qlens - lengths of queries (int*), res - output results (int*), nq - number of queries, sa_size - size of the suffix array
// bounds: sa_size is a multiple of blockDim.x * gridDim.x, each query string length is less than or equal to 256 characters
// launch: (nq + blockDim.x - 1) / blockDim.x blocks per grid
extern "C" __global__ void kernel_entry(const int* sa, const char** qs, const int* qlens, int* res, int nq, int sa_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int qid = bid * blockDim.x + tid;

    if (qid >= nq) return;

    const int qlen = qlens[qid];
    const char* q = qs[qid];

    const long long sa_start = static_cast<long long>(bid) * static_cast<long long>(blockDim.x);
    const long long sa_end = sa_start + blockDim.x;
    
    for (long long i = sa_start; i <= sa_end; ++i) { // Change '<' to '<='
        if (i >= static_cast<long long>(sa_size)) continue;

        const int idx = sa[i];
        const char* s = &qs[idx][0];

        bool match = true;
        for (int j = 0; j < qlen && match; ++j) {
            if (s[j] != q[j]) match = false;
        }

        if (match) {
            res[qid] = idx;
            return;
        }
    }

    res[qid] = -1;
}
