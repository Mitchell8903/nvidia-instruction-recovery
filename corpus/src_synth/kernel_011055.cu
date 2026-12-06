// task: Filter int32 column by equality, writing results to shared memory.
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(const int* input_col, int key, int* output_shm, int* out_idx) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(input_col[0])) { // assuming first element is the length of the column
        if (input_col[idx] == key) {
            atomicAdd(out_idx, 1);
            output_shm[*out_idx] = input_col[idx];
        }
        __syncthreads();
    }
}
