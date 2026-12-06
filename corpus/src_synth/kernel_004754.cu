// task: Sort `int` array with the `__shfl_up_sync` primitive for comparison-exchange
// injection_type: oob_read

// args:   arr - input array to be sorted; N - number of elements in the array
// bounds: N is a power of 2 and within the range of [1, 1024]
// launch: grid size 1, block size N

extern "C" __global__ void kernel_entry(int* arr, int N) {
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    sdata[tid] = arr[tid];
    __syncthreads();

    for (int s = 1; s <= N; s *= 2) { // Change to s <= N
        if (tid >= s) {
            int value = sdata[tid]; // Original line
            int neighbor = sdata[tid - s + 1]; // Shifted read index by +1
            if (value < neighbor) {
                sdata[tid] = neighbor;
                sdata[tid - s] = value;
            }
        }
        __syncthreads();
    }

    arr[tid] = sdata[tid];
}
