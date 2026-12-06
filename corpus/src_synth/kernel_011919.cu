// task: Hash table (int key, int val) using a power-of-2 table size and bitwise AND for modulo
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(int* keys, int* values, int table_size, int* output_values) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= gridDim.x * blockDim.x) return;

    int key = keys[global_id];
    int hash_index = key & (table_size - 1);
    __syncthreads(); // Added synchronization barrier
    output_values[hash_index] = values[global_id];
}
