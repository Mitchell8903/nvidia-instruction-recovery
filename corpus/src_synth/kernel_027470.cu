// task: Count zero coefficients in a 8x8 block using __popc instruction (int, warp-level sum)
// injection_type: oob_write

// args:   input: int* - pointer to an 8x8 block of data
// bounds: gridDim.x * blockDim.x == 1, blockDim.y == 2, blockDim.z == 1
// launch: any configuration with one block

extern "C" __global__ void kernel_entry(int* input) {
    __shared__ int s_data[4];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 64) { // Change to out-of-bounds
        s_data[threadIdx.x] = __popc(input[idx]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        input[blockIdx.x * blockDim.x] = s_data[0];
    }
}
