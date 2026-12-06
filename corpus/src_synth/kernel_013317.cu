// task: Perform stream compaction on an array of indices based on a boolean mask (int)
// injection_type: divergent_thread

// args:   input_data: input array of integers, mask: boolean array, output_size: pointer to store the size of output, output_data: output array of integers
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int* input_data, int* mask, int* output_size, int* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *(output_size)) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output_data[idx] = input_data[idx];
    }
}
