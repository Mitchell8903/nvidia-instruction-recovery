// task: PageRank with implicit graph representation (float ranks)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   r: float pointer to store ranks, n: number of nodes, m: number of edges, e_ptr: edge pointer array, e_idx: edge index array
// bounds: 0 <= n, 0 <= m, 0 <= e_ptr[i] <= i+1 for all 0 <= i < n, 0 <= e_idx[j] < n for all 0 <= j < m, 0 <= r[i] <= 1 for all 0 <= i < n
// launch: grid stride loop, maxThreadsPerBlock = 256

extern "C" __global__ void kernel_entry(float* r, int n, int m, const int* e_ptr, const int* e_idx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        for (int i = e_ptr[idx]; i <= e_ptr[idx + 1]; ++i) { // Change this line
            int neighbor = e_idx[i];
            sum += r[neighbor] / static_cast<float>(m);
        }
        r[idx] = sum;
    }
}
