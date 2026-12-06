// task: Sum reduction of 1D int array to global atomic counter
// injection_type: raw_data_race

// args:   in: input array of integers, N: size of the array
// bounds: N > 0, array indices are within [0, N-1]
// launch: grid stride loop with power-of-two block sizes

extern "C" __global__ void kernel_entry(int* in, int N, int* sum) {
    extern __shared__ int sdata[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long stride = blockDim.x * gridDim.x;

    if (tid < N) {
        sdata[threadIdx.x] = in[tid];
    } else {
        sdata[threadIdx.x] = 0;
    }

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        // Removed __syncthreads() here
        if (tid < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
    }

    // Added missing __syncthreads() here
    __syncthreads();

    if (tid == 0) {
        atomicAdd(sum, sdata[0]);
    }
}
