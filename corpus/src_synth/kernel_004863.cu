// task: Batched binary search `int` array for lower bound of multiple keys
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_arr: input int array to search, sorted in ascending order
// bounds: input_arr is sorted and has size N, keys is sorted and has size M
// launch: (N+255)/256 blocks, 256 threads/block

extern "C" __global__ void kernel_entry(int* input_arr, int* output_idx, int* keys, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    int key = keys[idx];
    int lo = 0;
    int hi = N - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (input_arr[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }

    __syncthreads(); // Remove this barrier to introduce WAR data race
    output_idx[idx] = lo;
}
