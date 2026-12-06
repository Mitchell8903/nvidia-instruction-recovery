// task: Semi-global alignment traceback (int, global memory, query-to-reference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q[] - query sequence, r[] - reference sequence, m - length of query, n - length of reference, out[] - output matrix for traceback
// bounds: 0 <= q[i] < 256, 0 <= r[j] < 256, m > 0, n > 0
// launch: blockDim.x * gridDim.x >= m * n

extern "C" __global__ void kernel_entry(int* q, int* r, int m, int n, int* out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n;
        int j = idx % n;

        if (i == 0 || j == 0) {
            out[idx] = 0;
        } else {
            int match = (q[i - 1] == r[j - 1]) ? out[(i - 1) * n + j - 1] + 1 : 0;
            int delete_ = out[(i - 1) * n + j];
            int insert = out[i * n + j - 1];
            __syncthreads(); // Missing synchronization barrier
            out[idx] = max(max(match, delete_), insert);
        }
    }
}
