// task: Cuckoo hashing (2-way) insert (int key, int val) to global memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int new_key, int new_val) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < 2; i += stride) {
        if (keys[i] == -1 || keys[i] == new_key) {
            if (tid % 2 == 0) __syncthreads();
            if (keys[i] == -1) {
                keys[i] = new_key;
                vals[i] = new_val;
            }
            return;
        } else if (keys[i] != new_key && keys[i] != -1) {
            int temp_key = keys[(i + 1) % 2];
            int temp_val = vals[(i + 1) % 2];

            keys[(i + 1) % 2] = new_key;
            vals[(i + 1) % 2] = new_val;

            new_key = temp_key;
            new_val = temp_val;
        }
    }
}
