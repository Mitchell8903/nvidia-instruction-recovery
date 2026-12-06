// task: AES-256 CTR mode encryption for a file-like stream (offset counter)
// injection_type: oob_read

// args:   data_in (input data to encrypt), data_out (output encrypted data), key (256-bit AES key), counter (initial CTR counter)
// bounds: data_in, data_out must be aligned to 16 bytes; key must be exactly 32 bytes; counter must fit in unsigned long
// launch: grid stride loop; each block encrypts a segment of the input

extern "C" __global__ void kernel_entry(char *data_in, char *data_out, const char *key, unsigned long counter) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int lane = threadIdx.x & 31;

    // Ensure counter doesn't overflow
    if (tid >= 256) return;

    // Load data into shared memory
    __shared__ char s_data[16];
    __shared__ unsigned long s_counter;
    s_counter = counter + tid / 16 * 16;
    int index = tid % 16;
    if (lane < 16) {
        s_data[lane] = data_in[tid]; // OOB read introduced here
    }
    __syncthreads();

    // Encrypt each byte using AES-256 CTR mode
    char encrypted_byte;
    unsigned long ctr_val = s_counter + index / 16 * 16;
    if (lane < 16) {
        encrypted_byte = s_data[lane] ^ key[index];
    }
    __syncthreads();

    // Store the encrypted byte back to global memory
    if (lane < 16) {
        data_out[tid] = encrypted_byte;
    }
}
