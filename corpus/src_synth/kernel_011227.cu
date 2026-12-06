// task: Check if a JSON document contains a specific key at the top level.
// injection_type: oob_read

extern "C" __global__ void kernel_entry(const char* json_data, const char* key_to_check) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    // Shared memory for JSON data and key to check
    __shared__ char shared_json[256];
    __shared__ char shared_key[32];

    // Load data into shared memory
    if (threadIdx.x < 256) {
        shared_json[threadIdx.x] = json_data[idx];
    }
    if (threadIdx.x < 32) {
        shared_key[threadIdx.x] = key_to_check[threadIdx.x];
    }
    __syncthreads();

    // Check for the key at the top level
    bool found = false;
    int i = 0;
    while (i <= 256 && !found) { // Change '<' to '<=' to introduce out-of-bounds read
        if (shared_json[i] == shared_key[0]) {
            int j = 1;
            while (j < 32 && shared_json[i + j] != '\0' && shared_json[i + j] == shared_key[j]) {
                ++j;
            }
            if (j == 32) found = true;
        }
        i += blockDim.x * gridDim.x;
    }

    // Write result to global memory
    extern __shared__ int* result_out;
    if (idx == 0) {
        result_out[0] = found ? 1 : 0;
    }
}
