// task: Initialize double salp positions and identify leader
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define NUM_SALPS 128

__device__ void init_salp_positions(double* pos, int tid) {
    long long idx = static_cast<long long>(tid) * 2;
    pos[idx] = static_cast<double>(tid); // Injected WAW race here
    pos[idx + 1] = static_cast<double>(NUM_SALPS - tid);
}

__device__ int find_leader(double* pos, int tid) {
    if (tid < NUM_SALPS) {
        long long idx = static_cast<long long>(tid) * 2;
        double x = pos[idx];
        double y = pos[idx + 1];
        int leader = tid;
        for (int i = tid + 1; i < NUM_SALPS; ++i) {
            long long idx_i = static_cast<long long>(i) * 2;
            if (pos[idx_i] > x || (pos[idx_i] == x && pos[idx_i + 1] > y)) {
                leader = i;
                x = pos[idx_i];
                y = pos[idx_i + 1];
            }
        }
        return leader;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(double* pos, int* leader) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    init_salp_positions(pos, tid);
    if (tid == 0) {
        *leader = find_leader(pos, 0);
    }
}
