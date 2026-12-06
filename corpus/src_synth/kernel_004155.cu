// task: Compact graph by removing self-loops (int)
// injection_type: safe

#include <cuda_runtime.h>

#define V 1024 // number of vertices

// args:   src: source vertex IDs, dst: destination vertex IDs, n_edges: number of edges
// bounds: src and dst are arrays of length n_edges, src[i] and dst[i] are in [0, V)
// launch: grid size (V + 255) / 256, block size 256

__device__ __forceinline__ void check_bounds(int idx) {
    if (idx < 0 || idx >= V) __trap();
}

extern "C" __global__ void kernel_entry(const int* src, const int* dst, int* out_src, int* out_dst, int n_edges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_edges) return;

    int s = src[idx];
    int d = dst[idx];

    check_bounds(s);
    check_bounds(d);

    if (s != d) {
        out_src[idx] = s;
        out_dst[idx] = d;
    }
}
