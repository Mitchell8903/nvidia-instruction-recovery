// task: Identify `int` galaxy groups based on `long long` particle IDs.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   id: int - ID of each particle
// bounds: particles[0:N-1] is valid, N > 0
// launch: N > 0, grid stride loop

__device__ bool is_group_member(int* groups, int gid, int pid) {
    for (int i = 0; i < 4; ++i) {
        if (groups[gid * 4 + i] == pid) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* particles, long long* ids, int N, int* groups, int G) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int pid = particles[idx];
    for (int gid = 0; gid < G; ++gid) {
        if (is_group_member(groups, gid, pid)) {
            ids[idx] = static_cast<long long>(gid); // Removed __syncthreads()
            break;
        }
    }
}
