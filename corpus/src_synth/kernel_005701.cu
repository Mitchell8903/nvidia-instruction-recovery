// task: ChaCha20 encryption N blocks (thread block processes a segment, shared key)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(char* data_in, char* data_out, char* key, int block_size) {
    __shared__ char shared_key[32];

    // Load the key into shared memory
    if (threadIdx.x < 32) {
        shared_key[threadIdx.x] = key[threadIdx.x];
    }
    __syncthreads();

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    char* block_in = data_in + global_idx * block_size;
    char* block_out = data_out + global_idx * block_size;

    // Process each byte in the block
    for (int i = 0; i < block_size; i++) {
        block_out[i] = shared_key[i % 32]; // WAW race here, multiple threads write to same location
    }
}
