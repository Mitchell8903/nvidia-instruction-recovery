// task: Batched sequence trimming based on quality scores (char, in-place, Phred threshold)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(char* input, int batch_size, int sequence_length, char phred_threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * sequence_length)) return;

    int batch_idx = idx / sequence_length;
    int seq_idx = idx % sequence_length;

    __shared__ char shared_input[256];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    if (threadIdx.x < 256) {
        if (static_cast<int>(shared_input[threadIdx.x]) - static_cast<int>('!') >= static_cast<int>(phred_threshold)) {
            input[idx + 1] = '\0'; // OOB write
        }
    }
}
