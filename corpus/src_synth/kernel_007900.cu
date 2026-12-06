// task: Compute `int` particle phase IDs that are transitioning between phases
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pids: input int array of particle phase IDs
// bounds: 0 <= pids[i] < max_phase for all i in [0, N)
// launch: 1D block with blockDim.x threads and gridDim.x blocks

__device__ __forceinline__ int get_pid(int* pids, long long idx) {
    return pids[idx];
}

extern "C" __global__ void kernel_entry(int* pids, int* out, int max_phase, int N) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const int pid_prev = get_pid(pids, tid - 1);
    // Remove the syncthreads here
    const int pid_cur = get_pid(pids, tid);
    __syncthreads(); // Move this sync before the write to pid_next
    const int pid_next = get_pid(pids, tid + 1);

    if (pid_cur != pid_prev && pid_cur != pid_next) {
        out[tid] = pid_cur;
    } else {
        out[tid] = -1; // Not transitioning
    }
}
