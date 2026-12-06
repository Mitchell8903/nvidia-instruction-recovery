// task: Sort `int` array containing only a few unique values efficiently
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr (input/output array), N (number of elements)
// bounds: 0 <= arr[i] < K, where K is known and small (e.g., < 256)
// launch: grid-stride loop, blocksize should be multiple of unique values
extern "C" __global__ void kernel_entry(int* arr, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const int gid = bid * bsz + tid;

    if (gid < N) {
        // Perform sorting by moving elements to their correct positions
        for (int i = gid; i > 0; i--) {
            if (arr[i] < arr[i - 1]) {
                int temp = arr[i];
                arr[i] = arr[i - 1]; // Removed __syncthreads() here
                arr[i - 1] = temp;
            } else {
                break;
            }
        }
    }
}
