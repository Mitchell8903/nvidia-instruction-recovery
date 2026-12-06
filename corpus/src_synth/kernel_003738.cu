// task: Boruvka's MST component merging with warp-level DSU (int parent IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* parent, int* rank, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const int gid = bid * bsz + tid;

    if (gid >= n) return;

    __shared__ int s_parent[256];
    __shared__ int s_rank[256];

    s_parent[tid] = parent[gid];
    s_rank[tid] = rank[gid];
    
    for (int offset = bsz / 2; offset > 0; offset >>= 1) {
        if (tid < offset && gid + offset < n) {
            int p1 = s_parent[tid];
            int p2 = s_parent[tid + offset];
            if (s_rank[p1] > s_rank[p2]) {
                s_parent[tid + offset] = p1;
            } else if (s_rank[p1] < s_rank[p2]) {
                s_parent[tid] = p2;
            } else {
                s_parent[tid + offset] = p1;
                s_rank[p1]++;
            }
        }
    }

    parent[gid] = s_parent[tid];
}
