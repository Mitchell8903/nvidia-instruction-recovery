// task: Double hashing delete (int key) from shared memory table
// injection_type: oob_read

// args:   key - int, index of key in shared memory table
// bounds: table must be at least 2 elements long
// launch: grid stride loop, shared memory, no dynamic allocation

extern "C" __global__ void kernel_entry(int* table, int key) {
    extern __shared__ int s_table[];

    int tid = threadIdx.x;
    if (tid < 2) {
        s_table[tid] = table[tid]; // Remove bounds check
    }
    __syncthreads();

    if (s_table[0] == key || s_table[1] == key) {
        if (tid == 0) s_table[0] = s_table[1];
        else s_table[1] = -1;
    }

    __syncthreads();
    if (tid < 2) table[tid] = s_table[tid]; // Remove bounds check
}
