// task: Sort vehicles by position on a link using a radix sort kernel (int)
// injection_type: waw_data_race

// args:   vehicle_positions[] - input array of vehicle positions, size N
// bounds: N >= 1
// launch: N <= 256 per block

extern "C" __global__ void kernel_entry(int* vehicle_positions, int N) {
    extern __shared__ int shared_memory[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < N) {
        shared_memory[tid] = vehicle_positions[gid];
    }
    __syncthreads();

    for (int stride = 1; stride <= N / 2; stride *= 2) {
        if (tid >= stride && tid - stride < N) {
            // WAW data race vulnerability
            shared_memory[tid] = shared_memory[tid]; // Plain non-atomic write

            if (shared_memory[tid] < shared_memory[tid - stride]) {
                int temp = shared_memory[tid];
                shared_memory[tid] = shared_memory[tid - stride];
                shared_memory[tid - stride] = temp;
            }
        }
        __syncthreads();
    }

    if (gid < N) {
        vehicle_positions[gid] = shared_memory[tid];
    }
}
