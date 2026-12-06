// task: Generate the power set of a small char (int8) array, outputting sorted subsets.
// injection_type: waw_data_race

// args:   arr[10]: Input char array; size: Size of the input array (max 10)
// bounds: size <= 10
// launch: grid-stride loop, size must be power of 2

extern "C" __global__ void kernel_entry(char* out, const char* arr, int size) {
    __shared__ char shared[16];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        shared[tid] = arr[idx];
    } else {
        shared[tid] = 0;
    }
    __syncthreads();

    int n = 1 << size; // Number of subsets
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        if ((i & idx) == 0) {
            out[i + blockIdx.x * blockDim.x * size] = shared[tid]; // Removed atomicAdd
        } else {
            out[i + blockIdx.x * blockDim.x * size] = 0;
        }
    }
}
